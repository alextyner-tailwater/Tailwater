"""Static Hubbard U + V (tailwater.hubbard_uv): derivatives, periodic phases, bond counting, the corrected SparseHR,
agreement with the U-only solver and with an earlier reference implementation, and the lambda-MnO2
U+V reference (Timrov et al. PBEsol+U+V gap 2.0517 eV; selected point U 4.76209 eV, V 2.5 eV, gap 2.05093 eV)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tailwater import hubbard_uv as UV
from tailwater._hubbard_core import HubbardSCF, Subspace

# Reference data that is not distributed with the package. Point TAILWATER_UV_REFERENCE at a folder holding
# ``reference/`` (uv_model.py and uv_sweep/) and ``mn2o4/`` to run those tests; without it they are skipped.
import os
_REF = Path(os.environ.get("TAILWATER_UV_REFERENCE", "/nonexistent"))
GM = _REF / "reference"
MNO2 = _REF / "mn2o4"


@pytest.fixture
def toy():
    rng = np.random.default_rng(16)
    k = np.array([[0, 0, 0], [.19, 0, 0], [.63, 0, 0]])
    a = rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4))
    return rng, k, (a + a.conj().transpose(0, 2, 1)) * .3


def toy_solver(h, k, v=.8, tr=False):
    groups = [dict(i=[[0, 1]], j=[[2, 3]], R=[[1, 0, 0]], v=[v])] if v else []
    return UV.UVSolver(h, k, [[0, 1]], [3.], groups, 2, kT=.2, tr=tr)


def test_auxiliary_gradient(toy):
    rng, k, h = toy
    m = toy_solver(h, k)
    x = rng.normal(size=12) * .12
    _, g, _ = m.objective(x)
    for _ in range(8):
        d = rng.normal(size=len(x))
        d /= np.linalg.norm(d)
        eps = 1e-5
        fd = (m.objective(x + eps * d)[0] - m.objective(x - eps * d)[0]) / (2 * eps)
        assert fd == pytest.approx(np.dot(g, d), abs=1e-7)


def test_periodic_phase_and_hermiticity(toy):
    _, k, h = toy
    m = toy_solver(h, k)
    p = np.zeros((1, 2, 2))
    t = [np.array([[[.1 + .2j, .03], [.04j, -.2]]])]
    for kk in k:
        c = m.correction(p, t, kk)
        np.testing.assert_allclose(c, c.conj().T)
        np.testing.assert_allclose(c[:2, 2:], t[0][0] * np.exp(2j * np.pi * kk[0]))
    _, rb, _, _ = m.density(p, t)
    eps = 1e-5
    tp, tm = [t[0].copy()], [t[0].copy()]
    tp[0][0, 0, 0] += eps
    tm[0][0, 0, 0] -= eps
    fd = (m.density(p, tp)[3]["noninteracting_free_energy_eV"]
          - m.density(p, tm)[3]["noninteracting_free_energy_eV"]) / (2 * eps)
    assert fd == pytest.approx(2 * rb[0][0, 0, 0].real, abs=1e-7)        # inverse phase in n_b


def test_u_only_matches_existing_u_solver(toy):
    _, k, h = toy
    m = toy_solver(h, k, v=0)
    p = np.array([[[.3, .1j], [-.1j, -.2]]])
    rd, _, e, _ = m.density(p, [])
    old = HubbardSCF(h, [Subspace(np.array([0, 1]), 3.)], 2, kT=.2)
    r0, e0, i0 = old.density(list(p))
    np.testing.assert_allclose(rd, r0, atol=1e-12)
    np.testing.assert_allclose(e, e0, atol=1e-12)
    _, _, st = m.objective(m.pack(p, []))
    assert st["model_free_energy_eV"] == pytest.approx(i0["model_free_energy_eV"], abs=1e-10)


def test_time_even_projection_idempotent(toy):
    rng = toy[0]
    a = rng.normal(size=(10, 6)) + 1j * rng.normal(size=(10, 6))
    np.testing.assert_allclose(UV.time_even(UV.time_even(a)), UV.time_even(a), atol=1e-12)


def test_per_bond_v_and_two_groups_gradient(toy):
    """Different V per bond and two block shapes (2x2 and 2x1 is not spinor; use 2x2 + 2x2 on other atoms)."""
    rng, k, _ = toy
    a = rng.normal(size=(3, 6, 6)) + 1j * rng.normal(size=(3, 6, 6))
    h = (a + a.conj().transpose(0, 2, 1)) * .3
    groups = [dict(i=[[0, 1], [0, 1]], j=[[2, 3], [2, 3]], R=[[0, 0, 0], [1, 0, 0]], v=[.5, 1.2]),
              dict(i=[[2, 3, 4, 5]], j=[[0, 1, 2, 3]], R=[[0, 1, 0]], v=[.7])]
    m = UV.UVSolver(h, k, [[0, 1], [4, 5]], [3., 2.], groups, 3, kT=.2, tr=False)
    x = rng.normal(size=len(m.pack(*m.initial()))) * .1
    _, g, _ = m.objective(x)
    for _ in range(6):
        d = rng.normal(size=len(x))
        d /= np.linalg.norm(d)
        eps = 1e-5
        fd = (m.objective(x + eps * d)[0] - m.objective(x - eps * d)[0]) / (2 * eps)
        assert fd == pytest.approx(np.dot(g, d), abs=1e-7)
    r = m.solve(maxiter=300, tol=1e-7)
    assert r["converged"]
    # self-consistency: P = U(1/2 - n), T = -V n_b
    np.testing.assert_allclose(r["p"], np.array([3., 2.])[:, None, None] * (.5 * np.eye(2) - r["rd"]), atol=1e-6)
    np.testing.assert_allclose(r["t"][0], -np.array([.5, 1.2])[:, None, None] * r["rb"][0], atol=1e-6)


@pytest.mark.skipif(not (GM / "uv_model.py").exists(), reason="reference uv_model.py not available (TAILWATER_UV_REFERENCE)")
def test_matches_original_uv_model(toy):
    rng, k, h = toy
    sys.path.insert(0, str(GM))
    try:
        from uv_model import UVModel
    finally:
        sys.path.remove(str(GM))
    old = UVModel(h, k, [[0, 1]], [[0, 1]], [[2, 3]], [[1, 0, 0]], ne=2, kt=.2, u=3., v=.8, tr=True)
    new = toy_solver(h, k, tr=True)
    for _ in range(4):
        x = rng.normal(size=12) * .1
        v0, g0, s0 = old.objective(x)
        v1, g1, s1 = new.objective(x)
        assert v1 == pytest.approx(v0, abs=1e-12)
        np.testing.assert_allclose(g1, g0, atol=1e-12)
        for key in ("model_free_energy_eV", "full_residual_eV", "residual_potential_eV", "intersite_energy_eV"):
            assert s1[key] == pytest.approx(s0[key], abs=1e-12)


def test_find_bonds_counts_each_bond_once():
    cell = np.eye(3) * 3.0
    frac = np.array([[0, 0, 0], [.5, 0, 0]])
    ab = UV.find_bonds(frac, cell, ["A", "B"], "A", "B", 1.6)          # B at ±1.5 Å along x: 2 bonds
    assert [(i, j, R) for i, j, R, _ in ab] == [(0, 1, (-1, 0, 0)), (0, 1, (0, 0, 0))]
    aa = UV.find_bonds(frac, cell, ["A", "A"], "A", "A", 1.6)          # same-element pair: each bond once
    assert len(aa) == 2 and all(d == pytest.approx(1.5) for *_, d in aa)
    self_img = UV.find_bonds(frac[:1], cell, ["A"], "A", "A", 3.1)      # images of one atom: 3 bonds, not 6
    assert len(self_img) == 3
    assert UV.parse_pairs([{"pair": "Mn-O", "V": 2.5, "cutoff": 2.5}, {"pair": "Mn-O", "V": 0}]) == \
        [dict(a="Mn", b="O", V=2.5, cutoff=2.5)]


def _toy_hr():
    """Two-site spinor model with an s shell on each 'atom' in a 1D chain (cubic cell, a = 2.5 Å)."""
    from tailwater.sparse import SparseHR
    rows, cols, Rs, vals = [0, 1, 2, 3, 0, 1], [2, 3, 0, 1, 2, 3], [[0, 0, 0]] * 2 + [[1, 0, 0]] * 2 + [[0, 1, 0]] * 2, \
        [-1.0, -1.0, -0.8, -0.8, -0.3, -0.3]
    hr = SparseHR(4, np.array([-.5, -.5, .6, .6]), np.array(rows), np.array(cols), np.array(Rs), np.array(vals, complex),
                  cell=np.diag([2.5, 2.5, 8.0]), positions=np.array([[0, 0, 0], [0, 0, 0], [.5, 0, 0], [.5, 0, 0]]))
    hr.basis = [dict(element="A", slots=[0, 1]), dict(element="B", slots=[0, 1])]
    return hr


def test_corrected_hr_reproduces_solver_hamiltonian():
    from ase import Atoms
    hr = _toy_hr()
    atoms = Atoms("AuB", scaled_positions=[[0, 0, 0], [.5, 0, 0]], cell=np.diag([2.5, 2.5, 8.0]), pbc=True)
    hr.basis = [dict(element="Au", slots=[0, 1]), dict(element="B", slots=[0, 1])]
    r = UV.run(hr, atoms, U=None, V=[{"pair": "Au-B", "V": 1.0, "cutoff": 2.6}], n_electrons=2, mesh=4, kT=.05,
               maxiter=300, tol=1e-7)
    s = r.summary_dict
    assert r.converged and s["v_pairs"][0]["bonds"] == 2             # B at ±1.25 Å along x; the y-images (2.8 Å) excluded
    solver, _ = UV.build_solver(hr, atoms, None, [{"pair": "Au-B", "V": 1.0, "cutoff": 2.6}], 2, 4, .05)
    for k, h0 in zip(solver.kpoints, solver.h0):
        np.testing.assert_allclose(r.hr.Hk(k).toarray(), h0 + solver.correction(r.state["p"], r.state["t"], k),
                                   atol=1e-12)
    assert s["energies"]["intersite_eV"] < 0 and all(b["occupation_norm"] > 0 for b in s["bonds"])


# ---------------------------------------------------------------- lambda-MnO2 (needs the saved benchmark data)
need_mno2 = pytest.mark.skipif(not (GM / "uv_sweep" / "input_4mesh.npz").exists() or not (MNO2 / "relaxed.npz").exists(),
                               reason="lambda-MnO2 U+V benchmark data not on this machine")


def _mno2_inputs():
    from pymatgen.core import Structure
    from tailwater.sparse import SparseHR
    hr = SparseHR.load(str(MNO2 / "relaxed.npz"))
    hr.basis = json.loads((MNO2 / "relaxed_basis.json").read_text())
    return hr, Structure.from_file(str(MNO2 / "relaxed.cif"))


@need_mno2
def test_mno2_bonds_and_h0_match_the_reference_input():
    hr, st = _mno2_inputs()
    solver, meta = UV.build_solver(hr, st, U={"Mn": 4.76209}, V=[{"pair": "Mn-O", "V": 2.5, "cutoff": 2.5}],
                                   n_electrons=432, mesh=2, kT=.025)
    ref = np.load(GM / "uv_sweep" / "input_2mesh.npz")
    assert meta["pairs"][0]["bonds"] == 96 and len(solver.groups) == 1
    g = solver.groups[0]
    mine = sorted(zip(map(tuple, g["i"]), map(tuple, g["j"]), map(tuple, g["R"])))
    theirs = sorted(zip(map(tuple, ref["bond_i"]), map(tuple, ref["bond_j"]), map(tuple, ref["bond_R"])))
    assert mine == theirs
    np.testing.assert_array_equal(solver.di, ref["d_indices"])
    np.testing.assert_allclose(solver.kpoints, ref["kpoints"])
    np.testing.assert_allclose(solver.h0, ref["h0"], atol=1e-12)


@need_mno2
def test_mno2_selected_point_replays_on_the_4_mesh():
    """The saved U 4.76209 / V 2.5 eV state is a fixed point of the ported solver: residual < 1e-5 eV and the
    published-calculation gap (2.0517 eV) to 0.8 meV."""
    d = GM / "uv_sweep"
    ref = np.load(d / "input_4mesh.npz")
    s = np.load(d / "u4.76209_v2.5_4mesh" / "state.npz")
    res = json.loads((d / "u4.76209_v2.5_4mesh" / "result.json").read_text())
    m = UV.UVSolver(ref["h0"], ref["kpoints"], ref["d_indices"], [4.76209] * len(ref["d_indices"]),
                    [dict(i=ref["bond_i"], j=ref["bond_j"], R=ref["bond_R"], v=[2.5] * len(ref["bond_i"]))], 432,
                    kT=.025, tr=True)
    _, _, st = m.objective(m.pack(s["p"], [s["t"]]))
    assert st["full_residual_eV"] < 1e-5
    assert st["electron_count"] == pytest.approx(432, abs=1e-8)
    assert st["gap_eV"] == pytest.approx(res["gap_eV"], abs=1e-9)
    assert st["gap_eV"] == pytest.approx(2.0517, abs=1e-3)
    np.testing.assert_allclose(st["eigenvalues"], s["eigenvalues"], atol=1e-8)
