"""Hubbard U, DFT inputs/readers, Auto long-range report, and the Material object."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import tailwater as tw
from tailwater import dft, hubbard
from tailwater.long_range_auto import auto, load_latents, plan

import lineup_toys as LT
import polar_toys as PT
from tb_toys import ase_cubic, cubic_semiconductor, d_shell_cubic

DATA = Path(__file__).parent / "data"


# ------------------------------------------------------------------ Hubbard
def test_hubbard_ferro_half_filled_d_shell():
    hr = d_shell_cubic(t=0.3)
    assert hubbard.d_elements(hr) == ["Ni"]
    r = hubbard.run(hr, U={"Ni": 6.0}, n_electrons=5, mesh=4, seed="ferro", kT=0.02, maxiter=400)
    assert r.converged and r.hr is not None and r.hr.num_wann == 10
    site = r.summary_dict["sites"][0]
    assert abs(site["d_population"] - 5.0) < 1e-3
    assert abs(abs(site["moment_muB"][2]) - 1.0) < 1e-3                # one unpaired spin
    assert r.summary_dict["baseline"]["gap_eV"] == 0.0 and r.summary_dict["corrected"]["gap_eV"] > 2.0
    weak = hubbard.run(hr, U={"Ni": 4.0}, n_electrons=5, mesh=4, seed="ferro", kT=0.02, maxiter=400)
    assert 0 < weak.summary_dict["corrected"]["gap_eV"] < r.summary_dict["corrected"]["gap_eV"]
    # the corrected Hamiltonian reproduces the self-consistent spectrum
    E = r.hr.eig(np.array([[0, 0, 0]]))
    assert np.sum(E < E[0, 4] + 1e-9) >= 5
    assert "converged" in r.summary()
    with pytest.raises(ValueError):
        hubbard.run(hr, U={})
    with pytest.raises(ValueError):
        hubbard.run(cubic_semiconductor(), U={"X": 3.0})


# ------------------------------------------------------------------ DFT
def _si_dir(tmp_path):
    st = Structure(Lattice([[0, 2.715, 2.715], [2.715, 0, 2.715], [2.715, 2.715, 0]]), ["Si", "Si"],
                   [[0, 0, 0], [0.25, 0.25, 0.25]])
    d = tmp_path / "structs"
    d.mkdir()
    st.to(filename=str(d / "Si.cif"))
    return d


def test_write_wannier_inputs_qe_and_vasp(tmp_path):
    d = _si_dir(tmp_path)
    mats = dft.write_wannier_inputs(d, tmp_path / "qe", code="qe")
    assert mats[0]["num_wann"] == 16 and (tmp_path / "qe" / "Si" / "Si.win").exists()
    assert (tmp_path / "qe" / "set_fermi.py").exists() and (tmp_path / "qe" / "README.md").exists()
    win = (tmp_path / "qe" / "Si" / "Si.win").read_text()
    assert "spinors" in win.lower() and "num_wann" in win
    mats_v = dft.write_wannier_inputs(d, tmp_path / "vasp", code="vasp")
    assert any(p.name == "INCAR" for p in (tmp_path / "vasp" / "Si").iterdir())
    assert mats_v[0]["num_bands"] > mats_v[0]["num_wann"]


def test_write_eigenvalue_inputs(tmp_path):
    d = _si_dir(tmp_path)
    mats = dft.write_eigenvalue_inputs(d, tmp_path / "eig", code="qe")
    assert mats[0]["nbnd"] >= 16 and (tmp_path / "eig" / "materials.csv").exists()
    with pytest.raises(ValueError):
        dft.write_eigenvalue_inputs(tmp_path / "nothing_here", tmp_path / "x")


def test_read_vasprun_and_anchor():
    r = dft.read_eigenvalues(DATA / "MoS2_vasp")
    assert r["code"] == "VASP" and r["reference"] == "VBM" and 1.0 < r["gap_eV"] < 1.8
    assert r["eigs"].shape[0] == r["nk"] == len(r["kfrac"])
    idx = dft.anchor_indices(r, r["eigs"], -1.0, 1.0)
    assert all(np.all(i >= -1) for i in idx)


def test_eigenvalue_targets_skip_non_soc(tmp_path):
    class NoCalls:
        cache_dir = tmp_path / "hr"
        model = None
        api_url = "https://example.invalid"

        def compute(self, st):
            raise AssertionError("no API call expected for a non-SOC run")
    root = tmp_path / "runs"
    (root / "MoS2").mkdir(parents=True)
    (root / "MoS2" / "vasprun.xml").write_bytes((DATA / "MoS2_vasp" / "vasprun.xml").read_bytes())
    pytest.importorskip("torch")
    items, rows = dft.eigenvalue_targets(root, NoCalls(), log=lambda *a: None)
    assert items == [] and rows == []


# ------------------------------------------------------------------ Auto long-range
def test_auto_bulk_skips_everything():
    atoms, hr, _ = PT.bulk()
    r = auto(hr, atoms)
    assert [s["key"] for s in r.report["steps"]] == ["alignment", "dipole", "polar"]   # Stage 2 listed only when on
    assert all(s["status"] == "skipped" for s in r.report["steps"])
    assert not np.any(r.U) and r.method.startswith("physics") and "material" in r.summary()
    assert plan(hr, atoms)["steps"][0]["key"] == "alignment"


def test_auto_phi_latents_apply_smoothed_stage1_and_stage2_only_on_request():
    from tailwater import lr_rules as LR
    from tailwater.lineup import orbital_atom_map
    atoms, hm, ht, info = LT.superlattice(n=4, nxy=2)
    n = len(atoms)
    rng = np.random.default_rng(0)
    phi = rng.normal(0, 0.3, n)
    V = rng.normal(0, 0.1, n)
    r = auto(hm, atoms, latents=dict(phi=phi, V=V), polar="off")
    st = {s["key"]: s["status"] for s in r.report["steps"]}
    assert st["alignment"] == "applied" and "electrostatics" not in st             # learned Stage 2 off and not listed
    Us, _ = LR.stage1_shift(atoms, phi)
    assert np.allclose(r.U, Us)
    r2 = auto(hm, atoms, latents=dict(phi=phi, V=V), polar="off", electrostatics="on")
    assert {s["key"]: s["status"] for s in r2.report["steps"]}["electrostatics"] == "forced"
    assert np.allclose(r2.U, Us + (V - V.mean()))
    aoo = orbital_atom_map(hm, atoms)
    assert np.allclose(r2.hr.on_site - hm.on_site, r2.U[aoo])
    with pytest.raises(ValueError):
        load_latents(dict(phi=phi[:-1]), atoms)
    with pytest.raises(ValueError):
        auto(hm, atoms, alignment="maybe")


def test_auto_builtin_stage1_is_reported_and_can_be_removed():
    from tailwater.lineup import orbital_atom_map
    atoms, hm, ht, info = LT.superlattice(n=4, nxy=2)
    n = len(atoms)
    U1 = np.linspace(-0.2, 0.2, n)
    lat = dict(phi=np.zeros(n), U_s1=U1, stage1_applied=1)
    r = auto(hm, atoms, latents=lat, polar="off")
    assert r.report["steps"][0]["status"] == "applied" and "Built into" in r.report["steps"][0]["reason"]
    assert np.allclose(r.hr.on_site, hm.on_site) and np.allclose(r.U, U1)       # nothing re-applied
    off = auto(hm, atoms, latents=lat, polar="off", alignment="off")
    aoo = orbital_atom_map(hm, atoms)
    assert np.allclose(off.hr.on_site - hm.on_site, -U1[aoo]) and np.allclose(off.U, 0.0)


def test_stage1_smoother_is_a_noop_in_one_material():
    from ase.build import bulk
    from tailwater import lr_rules as LR
    at = bulk("Si", "diamond", a=5.43).repeat((2, 2, 2))
    S = LR.smoother(at)
    assert np.allclose(np.asarray(S.sum(1)).ravel(), 1.0)
    phi = 0.3 + 0.01 * np.cos(2 * np.pi * at.get_scaled_positions()[:, 0] * 2)   # constant + lattice-periodic part
    U, info = LR.stage1_shift(at, phi, S=S)
    assert info["single_material"] and info["reference"] == "all atoms"
    assert np.abs(U).max() < 0.25 * 0.01                                          # periodic part suppressed
    U0, _ = LR.stage1_shift(at, np.full(len(at), 0.7), S=S)
    assert np.abs(U0).max() < 1e-12


def test_oxygen_density_dipole_on_ru_gate_stack():
    from ase.io import read
    from tailwater import lr_rules as LR
    at = read(str(DATA / "ru_stack" / "Y2O3.extxyz"))
    rec = LR.recommend(at)
    f = rec["features"]
    assert f["metal_contact"] and f["sio2_oxide_interfaces"] == 1 and not f["single_material"]
    assert [l["cls"] for l in rec["layers"]] == ["other", "SiO2", "oxide", "oxide", "metal"]
    assert abs(rec["kt_steps"][0]["step"] - (-0.271)) < 0.01                      # reference value
    c = rec["kt_shift"]
    metal = rec["layers"][4]["atoms"]
    assert np.allclose(c[metal], 0.0)                                             # gauge: metal unshifted
    U, info = LR.stage1_shift(at, np.zeros(len(at)), seg=rec["seg"])
    assert info["reference"] == "metal layers"


# ------------------------------------------------------------------ Material
class FakeClient:
    def __init__(self, hr):
        self.hr, self.calls = hr, 0

    def compute(self, structure, head=None, workdir=None, **kw):
        self.calls += 1
        return self.hr

    def __call__(self, structure):
        return self.compute(structure)


def test_material_end_to_end(tmp_path):
    pytest.importorskip("seekpath")
    hr = cubic_semiconductor()
    mat = tw.Material(ase_cubic(), client=FakeClient(hr), workdir=tmp_path / "m", autosave=True)
    mat.compute()
    assert mat.hr is hr and "raw" in repr(mat)
    b = mat.bands(project="shell")
    assert abs(b.gap()["gap"] - 2.0) < 1e-9
    d = mat.dos(mesh=6)
    assert d.dos.max() > 0
    m = mat.effective_masses()
    assert abs(m.gap - 2.0) < 1e-6
    assert list((tmp_path / "m" / "results").glob("*.json"))
    sc = mat.derive_supercell(np.diag([2, 1, 1]))
    assert sc.hr.num_wann == 4 and len(sc.structure) == 2
    df = sc.derive_defects(remove=[1], shifts={0: 0.2})
    assert df.hr.num_wann == 2
    sub = mat.derive_substitution(changes={0: "Bi"})
    assert sub.hr is None and sub.structure[0].specie.symbol == "Bi"
    with pytest.raises(KeyError):
        mat.bands(which="long_range")
    dev = mat.negf_device(axis=0, n_device=3, periodic=(False, False))
    assert dev.n_device == 3
    assert mat.assess()["headline"]


def test_dft_writers_accept_minimal_cif(tmp_path):
    """A CIF pymatgen rejects (no _atom_site_label) but ASE reads must still work, as in the app's Structure tab."""
    d = tmp_path / "s"
    d.mkdir()
    (d / "Cu.cif").write_text("data_Cu\n_cell_length_a 2.5527\n_cell_length_b 2.5527\n_cell_length_c 2.5527\n"
                              "_cell_angle_alpha 60\n_cell_angle_beta 60\n_cell_angle_gamma 60\n"
                              "_symmetry_space_group_name_H-M 'P 1'\nloop_\n_atom_site_type_symbol\n"
                              "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\nCu 0 0 0\n")
    assert dft.write_eigenvalue_inputs(d, tmp_path / "e")[0]["natoms"] == 1
    assert dft.write_wannier_inputs(d, tmp_path / "w", code="vasp")[0]["natoms"] == 1


def test_auto_physics_path_matches_long_range():
    from tailwater import long_range
    atoms, hm, ht, info = LT.mim(n_metal=4, n_a=8, nxy=2)
    lo = dict(zval={"Cu": 0.5, "Mg": 1.0, "O": 0.0}, lineup_opts=dict(neutrality_opts=dict(n_occ=hm.num_wann // 2)))
    r = auto(hm, atoms, polar="off", long_range_opts=lo)
    assert {s["key"]: s["status"] for s in r.report["steps"]}["alignment"] == "applied"
    ref = long_range(hm, atoms, align=True, polar=False, verbose=False, **lo)
    assert np.allclose(r.hr.on_site, ref.hr.on_site) and np.abs(ref.hr.on_site - hm.on_site).max() > 0.1
