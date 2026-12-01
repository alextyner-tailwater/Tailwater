"""Phonons (ASE calculator + phonopy), SCPH, Born charges / eps (toy Hamiltonian source), finite-difference e-ph."""
import numpy as np
import pytest
from ase import Atoms
from pymatgen.core import Lattice, Structure
from scipy.constants import atomic_mass, elementary_charge, epsilon_0
from scipy.optimize import brentq

from tb_toys import GeometrySource, SpringCalculator, rocksalt_chain

phonopy = pytest.importorskip("phonopy")
from tailwater import phonons as P  # noqa: E402
from tailwater.conventions import EV_PER_AMU_A2, THZ_TO_CM  # noqa: E402

M = 12.0                         # amu (both atoms the same element so mu = M/2)


def dimer_chain(a=5.0, b=8.0):
    """Two identical atoms along x at a/2 spacing; springs only along the chain (b > rcut)."""
    return Atoms("C2", cell=np.diag([a, b, b]), positions=[[0, b / 2, b / 2], [a / 2, b / 2, b / 2]], pbc=True)


def test_gamma_phonons_optical_mode_analytic():
    k = 5.0
    ph = P.gamma_phonons(dimer_chain(), SpringCalculator(k=k, r0=2.5, rcut=3.0), supercell=(2, 1, 1), disp=0.01)
    w = 2 * np.pi * ph.freq_THz * 1e12
    w_exp = np.sqrt(4 * k / M * EV_PER_AMU_A2)               # omega^2 = 2k/mu, mu = M/2
    assert np.isclose(w.max(), w_exp, rtol=1e-3)
    assert len(ph.acoustic) == 3 and all(f > -5 for f in ph.imaginary_cm)    # transverse modes: numerical zeros
    assert "modes" in ph.summary()


def test_gamma_phonons_save_load_and_relax(tmp_path):
    at = dimer_chain()
    at.positions[1, 0] += 0.05                                 # off equilibrium: relax brings it back
    ph = P.gamma_phonons(at, SpringCalculator(k=5.0, r0=2.5, rcut=3.0), supercell=(2, 1, 1), relax="atoms",
                         fmax=1e-4)
    assert ph.meta["relax"]["converged"]
    p = ph.save(tmp_path / "g.npz")
    back = P.GammaPhonons.load(p)
    assert np.allclose(back.freq_THz, ph.freq_THz) and back.symbols == ph.symbols


def test_from_phonopy_dispersion_dos(tmp_path):
    calc = SpringCalculator(k=5.0, r0=2.5, rcut=3.0)
    obj = P.force_constants(dimer_chain(), calc, supercell=(3, 1, 1))
    obj.save(str(tmp_path / "phonopy_params.yaml"), settings={"force_constants": True})
    imp = P.from_phonopy(tmp_path / "phonopy_params.yaml")
    ref = P.gamma_phonons(dimer_chain(), calc, supercell=(3, 1, 1))
    assert np.allclose(np.sort(imp.freq_THz), np.sort(ref.freq_THz), atol=1e-6)
    disp = P.dispersion(obj, path=[("Γ", [0, 0, 0]), ("X", [0.5, 0, 0])])
    assert disp.freq_THz.shape[1] == 6
    f, d = P.phonon_dos(obj, mesh=(8, 1, 1), sigma=0.1)
    assert len(f) == len(d) > 10


def test_scph_matches_independent_scha():
    k, c, T = 5.0, 40.0, 300.0
    calc = SpringCalculator(k=k, r0=2.5, c=c, rcut=3.0)
    ph = P.gamma_phonons(dimer_chain(), calc, supercell=(2, 1, 1))
    f_opt = ph.freq_cm.max()
    out = P.scph(ph, calc, T=T, below_cm=f_opt + 10)
    rec = max(out.meta["scph"]["modes"], key=lambda r: r["harmonic_cm"])     # the bond-stretching optical mode
    # independent: E(Q) = (k/mu) Q^2 + c/(2 mu^2) Q^4 per cell for the optical coordinate, mu = M/2
    mu = M / 2
    w02, b = 2 * k / mu, c / (2 * mu ** 2)
    W2 = brentq(lambda W2: W2 - w02 - 12 * b * P._q2(W2, T), 1e-6, 50.0)
    f_exp = np.sqrt(W2 * EV_PER_AMU_A2) / (2 * np.pi) / 1e12 * THZ_TO_CM
    assert abs(rec["scph_cm"] - f_exp) < 0.5 and rec["scph_cm"] > rec["harmonic_cm"]
    assert abs(rec["quartic_avg"] - b) / b < 0.02
    assert out.meta["harmonic_cm"] is not None


# ------------------------------------------------------------------ dielectric
from tailwater import dielectric as D  # noqa: E402


def test_eps_ionic_analytic():
    st = rocksalt_chain()
    Z = np.zeros((2, 3, 3))
    Z[0] = np.diag([2.0, 1.0, 1.0])
    Z[1] = -Z[0]
    ev = np.zeros((6, 6))
    for i in range(3):
        ev[i, i] = ev[3 + i, i] = 1 / np.sqrt(2)            # acoustic
        ev[i, 3 + i], ev[3 + i, 3 + i] = 1 / np.sqrt(2), -1 / np.sqrt(2)
    f = np.array([0, 0, 0, 5.0, 6.0, 6.0])
    ph = P.GammaPhonons(np.asarray(st.lattice.matrix), np.asarray(st.frac_coords), ["Na", "Cl"],
                        np.array([M, M]), f, ev)
    T, modes = D.eps_ionic(Z, ph)
    V = st.volume * 1e-30
    Zt = 2.0 * elementary_charge * np.sqrt(2) / np.sqrt(M * atomic_mass)
    exp = Zt ** 2 / (2 * np.pi * 5e12) ** 2 / (epsilon_0 * V)
    assert np.isclose(T[0, 0], exp, rtol=1e-10) and modes[3]["kind"] == "IR-active"
    f2 = f.copy()
    f2[3] = -1.0
    with pytest.raises(ValueError):
        D.eps_ionic(Z, P.GammaPhonons(ph.cell, ph.frac, ph.symbols, ph.masses, f2, ev))
    T2, m2 = D.eps_ionic(Z, P.GammaPhonons(ph.cell, ph.frac, ph.symbols, ph.masses, f2, ev), soft="exclude")
    assert m2[3]["kind"] == "excluded (soft)" and T2[0, 0] == 0


def _src(wrap=False):
    return GeometrySource({"Na": 2.0, "Cl": -2.0}, t0=1.0, d0=2.5, lam=0.5, cutoff=3.2, wrap=wrap)


def test_born_charges_toy_sum_rule_and_rigid_part():
    st = rocksalt_chain()
    src = _src()
    cost = D.born_charges(st, src, dry_run=True)
    assert cost["per_displacement"] == 1 + 6 * 2 and cost["total"] == 1 + 2 * 6 * 2
    r = D.born_charges(st, src, n_occ=1)
    Z = r.Z
    assert r.asr < 1e-3 and np.isclose(Z[0, 0, 0], -Z[1, 0, 0], atol=1e-6)
    # rigid (non-bonding) directions: Z_yy = zion - Loewdin occupation of the atom's own orbital
    hr = src(st)
    E, V = np.linalg.eigh(hr.Hk([0, 0, 0]).toarray())
    from tailwater.conventions import kmesh
    from tailwater.hr import eig
    _, Vk = eig(hr, kmesh([24, 1, 1]), vectors=True)
    occ_na = float(np.mean(np.abs(Vk[:, 0, 0]) ** 2))
    assert np.isclose(Z[0, 1, 1], r.zion[0] - occ_na, atol=2e-3)
    assert abs(Z[0, 0, 0]) > abs(Z[0, 1, 1])                 # bond-stretch (anomalous) part along the chain
    assert "Born charges" in r.summary() and len(r.per_delta) == 2


def test_born_charges_invariant_to_backend_wrapping():
    st = rocksalt_chain()
    a = D.born_charges(st, _src(wrap=False), n_occ=1).Z
    b = D.born_charges(st, _src(wrap=True), n_occ=1).Z           # -delta on the atom at x=0 lands at x ~ a
    assert np.allclose(a, b, atol=1e-8)


def test_align_to_reference():
    hr = _src()(rocksalt_chain())
    from tailwater.conventions import reduced_positions
    ref = reduced_positions(hr)
    moved = hr.copy()
    moved.positions = moved.positions + np.array([[5.0, 0, 0], [0, 0, 0]])
    moved.Rs = moved.Rs.copy()
    back = D.align_to_reference(moved, ref)
    assert np.allclose(reduced_positions(back), ref)


def test_static_with_override_and_eps_inf():
    st = rocksalt_chain()
    ev = np.eye(6)
    ph = P.GammaPhonons(np.asarray(st.lattice.matrix), np.asarray(st.frac_coords), ["Na", "Cl"],
                        np.array([M, M]), np.array([0, 0, 0, 5.0, 6.0, 6.0]), ev)
    r = D.static(st, _src(), phonons=ph, eps_inf_override=2.0, n_occ=1)
    assert np.allclose(r.eps_inf, 2 * np.eye(3)) and r.eps_ionic.shape == (3, 3) and r.eps_0 is not None
    assert "eps_0" in r.summary()
    assert D.static(st, _src(), phonons=ph, dry_run=True)["total"] == 25
    pytest.importorskip("wannierberri")
    e = D.eps_inf(_src()(st), n_occ=1, nk=8)
    assert e[0, 0] > 1.05 and np.isclose(e[1, 1], 1.0, atol=1e-6)


def test_valence_and_ionic_charges():
    st = rocksalt_chain()
    assert D.valence_electrons(st) == 16
    hr = _src()(st)
    assert D.ionic_charges(hr, st, 1) == [0, 1]


# ------------------------------------------------------------------ e-ph (finite differences)
from tailwater import eph as EP  # noqa: E402


def sc_po(a=3.0):
    return Structure(Lattice.cubic(a), ["Al"], [[0, 0, 0]])


def test_eph_plan_dry_run_and_helpers():
    p = EP.plan(sc_po(), N=2, h=0.01)
    assert len(p["structures"]) == 2 + 6 and p["labels"][0] == "primitive"
    src = GeometrySource({"Al": 0.0}, t0=1.0, d0=3.0, lam=0.7, cutoff=3.2)
    c = EP.run(sc_po(), src, N=2, dry_run=True)
    assert c["total"] == 8 and c["supercell_atoms"] == 8
    assert EP.neutral_electrons(sc_po()) is not None
    assert not EP.is_uncut(src(sc_po()))


def test_eph_end_to_end_toy_metal(tmp_path):
    st = sc_po(3.0)
    src = GeometrySource({"Al": 0.0}, t0=1.0, d0=3.0, lam=0.7, cutoff=3.2)
    calc = SpringCalculator(k=4.0, r0=[3.0, 3.0 * np.sqrt(2)], rcut=4.4)
    ph = EP.phonon_grids(st, calc, supercell=(3, 3, 3), grids=(4,))
    with pytest.raises(RuntimeError):
        EP.run(st, src, ph, N=2, nk=8, nq=4)                    # cut-H guard
    r = EP.run(st, src, ph, N=2, h=0.01, nk=8, nq=4, check_uncut=False, workers=1, out_dir=tmp_path / "eph")
    assert r.lambda_ep > 0 and r.omega_log_meV > 0
    assert "lambda" in r.summary()
    assert (tmp_path / "eph" / "summary.json").exists()
