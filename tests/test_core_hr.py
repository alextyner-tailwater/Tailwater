"""Lazy import, conventions, the Hamiltonian resolver, batched H(k) / eig, orbital basis and groups, SparseHR I/O."""
import subprocess
import sys

import numpy as np
import pytest

import tailwater as tw
from tailwater import SparseHR
from tailwater.conventions import fermi_dirac, k_cart, k_frac, kmesh, recip, reduced_positions, wrap_positions
from tailwater.hr import HkBatch, as_hr, basis_of, default_electrons, eig, eig_weights, fat_weights, memory_chunk, \
    orbital_groups, orbital_table

from tb_toys import cubic_s, cubic_semiconductor, haldane, ssh_chain


def test_import_is_light():
    code = "import sys, tailwater; print('torch' in sys.modules, 'e3nn' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["False", "False"]


def test_every_public_name_resolves():
    for n in tw.__all__:
        assert getattr(tw, n) is not None, n


def test_shadowing_names_stay_functions():
    import tailwater.long_range  # noqa: F401  (submodule import must not replace the function attribute)
    assert callable(tw.long_range) and not hasattr(tw.long_range, "__path__")
    assert callable(tw.cohp) and callable(tw.fermi_surface)


def test_recip_and_k_conversions():
    A = np.array([[3.0, 0, 0], [1.0, 2.5, 0], [0.2, 0.3, 4.0]])
    B = recip(A)
    assert np.allclose(A @ B.T, 2 * np.pi * np.eye(3))
    f = np.array([[0.1, -0.3, 0.25]])
    assert np.allclose(k_frac(k_cart(f, A), A), f)


def test_kmesh_vacuum_and_shift():
    k = kmesh(4, vacuum_axes=[2])
    assert k.shape == (16, 3) and np.all(k[:, 2] == 0)
    ks = kmesh([2, 2, 2], shift=True)
    assert np.allclose(np.unique(ks[:, 0]), [0.25, 0.75])


def test_fermi_dirac():
    assert fermi_dirac(-1.0) == 1.0 and fermi_dirac(1.0) == 0.0 and fermi_dirac(0.0) == 0.5
    assert abs(fermi_dirac(0.0, 0.0, 0.1) - 0.5) < 1e-12


def test_hkbatch_matches_sparse_hk():
    hr = haldane()
    ks = np.random.default_rng(0).random((5, 3))
    H = HkBatch(hr)(ks)
    for k, Hk in zip(ks, H):
        assert np.allclose(Hk, hr.Hk(k).toarray())
        assert np.allclose(Hk, Hk.conj().T)


def test_eig_analytic_and_vectors():
    hr = cubic_s(t=1.0)
    ks = np.array([[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0.5]])
    E = eig(hr, ks)
    assert np.allclose(E[:, 0], [-6, -2, 6])
    E2, V = eig(hr, ks, vectors=True, chunk=1)
    assert np.allclose(E2, E) and V.shape == (3, 1, 1)
    assert np.allclose(hr.eig(ks), E)


def test_memory_chunk_bounds():
    assert memory_chunk(10, budget_mb=1) >= 1
    assert memory_chunk(4000, budget_mb=1) == 1


def test_as_hr_tbmodels_roundtrip_and_files(tmp_path):
    hr = haldane()
    m = hr.to_tbmodels()
    back = as_hr(m)
    ks = np.random.default_rng(1).random((4, 3))
    assert np.allclose(eig(back, ks), eig(hr, ks))
    p = tmp_path / "h.hdf5"
    m.to_hdf5_file(str(p))
    assert np.allclose(eig(as_hr(str(p)), ks), eig(hr, ks))
    hr.save(tmp_path / "h.npz")
    assert np.allclose(eig(as_hr(str(tmp_path / "h.npz")), ks), eig(hr, ks))
    with pytest.raises(TypeError):
        as_hr(42)
    with pytest.raises(ValueError):
        as_hr(str(tmp_path / "h.xyz"))


def test_sparsehr_basis_meta_roundtrip_and_copy(tmp_path):
    hr = cubic_semiconductor()
    hr.meta["model"] = "V5"
    hr.save(tmp_path / "x.npz")
    r = SparseHR.load(tmp_path / "x.npz")
    assert r.basis == hr.basis and r.meta["model"] == "V5"
    c = r.copy()
    c.on_site[0] += 1
    assert r.on_site[0] != c.on_site[0]


def test_wrap_positions_isospectral_and_position_gauge_invariant():
    hr = ssh_chain()
    hr.positions = hr.positions.copy()
    hr.positions[1, 0] -= hr.cell[0, 0]                     # orbital 1 one cell to the left
    w = wrap_positions(hr)
    tau = reduced_positions(w)
    assert np.all((tau >= 0) & (tau < 1))
    ks = np.random.default_rng(2).random((5, 3))
    assert np.allclose(eig(w, ks), eig(hr, ks))
    a, b = hr.to_tbmodels(), w.to_tbmodels()
    for k in ks:
        assert np.allclose(a.hamilton(k, convention=1), b.hamilton(k, convention=1))


def test_basis_groups_and_weights():
    hr = cubic_semiconductor()
    assert basis_of(hr) == hr.basis
    assert orbital_table(hr.basis) == [(0, "X", "s"), (0, "X", "p")]
    g = orbital_groups(hr, "shell")
    assert [x[0] for x in g] == ["s", "p"]
    assert orbital_groups(hr, "atom") == [("X0", [0, 1])]
    assert orbital_groups(hr, {"a": [0]}) == [("a", [0])]
    with pytest.raises(ValueError):
        orbital_groups(hr, "atoms")
    with pytest.raises(ValueError):
        orbital_groups(hr, "bogus")
    E, W = eig_weights(hr, np.zeros((1, 3)), g)
    assert np.allclose(W.sum(0), 1.0)
    V = np.eye(2)[None]
    assert np.allclose(fat_weights(V, g)[:, 0], np.eye(2))


def test_basis_of_default_projections_from_structure():
    from ase import Atoms
    at = Atoms("Si2", cell=np.eye(3) * 5.4, scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25]], pbc=True)
    hr = SparseHR(16, np.zeros(16), [], [], np.zeros((0, 3)), [], cell=at.cell[:], positions=np.zeros((16, 3)))
    b = basis_of(hr, structure=at)
    assert [x["element"] for x in b] == ["Si", "Si"] and sum(len(x["slots"]) for x in b) == 16
    with pytest.raises(ValueError):
        basis_of(SparseHR(3, np.zeros(3), [], [], np.zeros((0, 3)), []))


def test_default_electrons():
    assert default_electrons(cubic_semiconductor(), mesh=4) == 1


def test_0_13_public_api_unchanged():
    """Every top-level name of 0.13 still resolves to the same object (no silent remapping by the lazy __init__)."""
    import importlib
    import json
    from pathlib import Path
    old = json.loads((Path(__file__).parent / "data" / "exports_0_13.json").read_text())
    for name, mod in old.items():
        assert getattr(tw, name) is getattr(importlib.import_module("tailwater." + mod), name), name
