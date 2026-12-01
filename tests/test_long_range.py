"""tailwater.long_range / tailwater.polar against toy crystals with known answers.

* the Berry-phase polarization of a bulk dimer chain (translation invariance, ionic limit)
* the surface theorem: the bound charge a slab's own charges put on its surface equals the bulk
  Berry-phase polarization (the model-internal consistency that makes the method reference-free)
* self-consistent compensation of a polar slab (the field would close the gap)
* a polarization jump between two segments of a periodic chain
* non-polar stacks and bulk pass through (long_range = the zero-field lineup, or nothing)
"""
import numpy as np
import pytest

import lineup_toys as T
import polar_toys as P
from tailwater import long_range, bulk_polarization, planar_regions
from tailwater.lineup import ZeroFieldLineup
from tailwater.polar import plane_period, stacking_frame, E_PER_A2

KW = dict(device="numpy", verbose=False)


def test_bulk_polarization_translation_invariant_and_ionic_limit():
    atoms, hr, _ = P.bulk(d1=1.2, delta=20.0)
    r = bulk_polarization(hr, atoms, axis=2, zval=P.ZV, n_string=12, n_perp=2)
    assert r["fraction"] == pytest.approx(1 - 1.2 / 4.0, abs=0.01)          # electron on the anion
    atoms2, hr2, _ = P.chain([(1, 1.2, ("Na", "Cl"))], periodic=True, delta=20.0, z0=1.7)
    r2 = bulk_polarization(hr2, atoms2, axis=2, zval=P.ZV, n_string=12, n_perp=2)
    assert (r2["fraction"] - r["fraction"] + 0.5) % 1.0 - 0.5 == pytest.approx(0.0, abs=1e-9)


def test_surface_theorem_slab_charge_equals_bulk_berry_phase():
    kw = dict(delta=1.6, t1=1.4, t2=0.6, txy=0.2)
    ab, hb, _ = P.bulk(**kw)
    Pb = bulk_polarization(hb, ab, axis=2, zval=P.ZV, n_string=24, n_perp=6)
    atoms, hr, _ = P.slab(n=8, **kw)
    res = long_range(hr, atoms, zval=P.ZV, polar_opts=dict(mode="sheets_only", bound_charge="model"), **KW)
    top = next(s for s in res.polar.sheets if s.right == "vacuum")
    q = Pb["quantum"]
    assert ((top.sigma - Pb["P"]) / q + 0.5) % 1.0 - 0.5 == pytest.approx(0.0, abs=2e-3)
    assert top.significant and res.geometry["kind"] == "slab"


def test_formal_bound_charge_is_the_ionic_limit():
    """default bound_charge="formal": Na(+1)/Cl(-1) dimers d1 apart with period p -> sheets -+ d1/p e per cell,
    whatever the model's (partial) charges are"""
    atoms, hr, _ = P.slab(n=8, d1=1.2, delta=1.6, t1=1.4, t2=0.6, txy=0.2)
    res = long_range(hr, atoms, zval=P.ZV, polar_opts=dict(mode="sheets_only"), **KW)
    top = next(s for s in res.polar.sheets if s.right == "vacuum")
    bot = next(s for s in res.polar.sheets if s.left == "vacuum")
    assert top.sigma_e == pytest.approx(-1.2 / 4.0, abs=1e-6) and bot.sigma_e == pytest.approx(1.2 / 4.0, abs=1e-6)


def test_polar_slab_is_compensated_self_consistently():
    atoms, hr, _ = P.slab(n=10, d1=1.0, delta=1.0, t1=1.2, t2=0.6, txy=0.2)
    res = long_range(hr, atoms, zval=P.ZV, **KW)
    p = res.polar
    assert p.applied and p.converged
    sig = max(abs(s.sigma_e) for s in p.sheets)
    assert p.moved_charge == pytest.approx(sig, rel=0.1)                   # the surfaces are compensated
    assert any(f["flag"] == "metallized" for f in res.flags)
    assert np.allclose(res.hr.on_site, hr.on_site + p.U_atom[np.arange(len(atoms))], atol=1e-9)


def test_polarization_jump_between_segments():
    kw = dict(delta=1.6, t1=1.4, t2=0.6, txy=0.2)
    atoms, hr, seg = P.chain([(6, 1.0, ("Na", "Cl")), (6, 1.5, ("K", "Br"))], periodic=True, **kw)
    res = long_range(hr, atoms, labels=np.where(seg == 0, "A", "B"), align=False, zval=P.ZV,
                     polar_opts=dict(bound_charge="model"), **KW)
    aa, ha, _ = P.bulk(d1=1.0, **kw)
    ab, hb, _ = P.bulk(d1=1.5, species=("K", "Br"), **kw)
    Pa = bulk_polarization(ha, aa, axis=2, zval=P.ZV, n_string=24, n_perp=6)
    Pb = bulk_polarization(hb, ab, axis=2, zval=P.ZV, n_string=24, n_perp=6)
    jump = ((Pa["P"] - Pb["P"]) / Pa["quantum"] + 0.5) % 1.0 - 0.5
    s = next(x for x in res.polar.sheets if (x.left, x.right) == ("A", "B"))
    assert s.sigma / Pa["quantum"] == pytest.approx(jump, abs=3e-3)
    assert res.geometry["kind"] == "superlattice" and res.polar.applied and res.polar.converged
    # the sawtooth: the two layers drop by equal and opposite amounts
    d = res.polar.drop
    assert d["A"] == pytest.approx(-d["B"], abs=0.02) and abs(d["A"]) > 0.05      # drops read 0.01 A inside steep boundaries


def test_bulk_needs_nothing():
    atoms, hr, _ = P.bulk()
    res = long_range(hr, atoms, zval=P.ZV, **KW)
    assert res.applied == [] and res.hr is hr and res.geometry["kind"] == "bulk"


def test_non_polar_stack_is_the_zero_field_lineup():
    atoms, hm, ht, info = T.slab()
    zv = {"Cu": 0.5, "Mg": 1.0, "O": 0.0, "Ca": 1.0, "S": 0.0}
    lo = dict(neutrality_opts=dict(n_occ=hm.num_wann // 2))
    ref = ZeroFieldLineup(hm, atoms, reference="metal", steps="neutrality", **lo, **KW).run()
    res = long_range(hm, atoms, zval=zv, lineup_opts=lo, **KW)
    assert res.lineup is not None and np.allclose(res.lineup.atom_shift, ref.atom_shift, atol=1e-8)
    assert "polar field (self-consistent)" not in res.applied               # rock salt (001): no bound charge
    assert all(not s.significant for s in res.polar.sheets)


def test_regions_and_period():
    L = 20.0
    s = np.array([1.0, 1.6, 3.0, 3.6, 5.0, 5.6, 7.0, 7.6, 12.0, 12.4])
    groups = {"X": np.arange(8), "Y": np.array([8, 9])}
    regs = planar_regions(s, L, groups, vacuum_min=3.5)
    assert [r.label for r in regs] == ["X", "vacuum", "Y", "vacuum"]
    assert regs[0].lo == pytest.approx(1.0, abs=1e-4) and regs[0].hi == pytest.approx(7.6, abs=1e-4)
    q = np.array([1, -1] * 4 + [0.5, -0.5], float)
    assert plane_period(s[:8], q[:8]) == pytest.approx(2.0)
    rng = np.random.default_rng(0)
    assert plane_period(rng.uniform(0, 10, 30), rng.normal(size=30)) is None


def test_thin_layer_keeps_its_period_and_bound_charge():
    """a crystalline layer too thin to show its charge period inside the interior window (3 dimers here) takes
    the structural period of the whole layer: its formal sheet equals the thick-layer value (was flagged as
    amorphous 'below noise' and dropped)"""
    kw = dict(delta=1.6, t1=1.4, t2=0.6, txy=0.2)
    sig = {}
    for nA in (3, 8):
        atoms, hr, seg = P.chain([(nA, 1.0, ("Na", "Cl")), (10, 1.5, ("K", "Br"))], periodic=True, **kw)
        res = long_range(hr, atoms, labels=np.where(seg == 0, "A", "B"), align=False, zval=P.ZV,
                         polar_opts=dict(mode="sheets_only"), **KW)
        s = next(x for x in res.polar.sheets if (x.left, x.right) == ("A", "B"))
        assert s.significant and res.polar.regions[0].period == pytest.approx(4.0, abs=1e-6)
        sig[nA] = s.sigma_e
    assert sig[3] == pytest.approx((1.5 - 1.0) / 4.0, abs=1e-6) and sig[8] == pytest.approx(sig[3], abs=1e-6)


def test_one_charge_model_for_the_whole_stack():
    """a layer with no charge-balanced formal assignment switches EVERY layer to the model's charges: mixing would
    count the charge transferred at their interface on one side only and invent a bound sheet. Here segment B has
    the same Hamiltonian and valences as A, but its species (Na-Li) have no formal assignment, so no sheet exists."""
    kw = dict(delta=1.6, t1=1.4, t2=0.6, txy=0.2)
    atoms, hr, seg = P.chain([(6, 1.2, ("Na", "Cl")), (6, 1.2, ("Na", "Li"))], periodic=True, **kw)
    zv = dict(P.ZV, Li=0.0)
    lab = np.where(seg == 0, "A", "B")
    res = long_range(hr, atoms, labels=lab, align=False, zval=zv, polar_opts=dict(mode="sheets_only"), **KW)
    ref = long_range(hr, atoms, labels=lab, align=False, zval=zv,
                     polar_opts=dict(mode="sheets_only", bound_charge="model"), **KW)
    flag = next(f for f in res.flags if f["flag"] == "formal_charge_undefined")
    assert flag["regions"] == ["B"] and "every layer" in flag["note"]
    for s, r in zip(res.polar.sheets, ref.polar.sheets):
        assert s.sigma_e == pytest.approx(r.sigma_e, abs=1e-12)
        assert abs(s.sigma_e) < 1e-6 and not s.significant


def test_unconverged_field_is_not_applied():
    """a self-consistent field stopped before convergence leaves the zero-field model untouched (it used to be
    applied as it stood, with only a flag)"""
    atoms, hr, _ = P.slab(n=10, d1=1.0, delta=1.0, t1=1.2, t2=0.6, txy=0.2)
    res = long_range(hr, atoms, zval=P.ZV, polar_opts=dict(maxiter=2), **KW)
    assert not res.polar.applied and not res.polar.converged
    assert "polar field (self-consistent)" not in res.applied
    assert np.array_equal(np.asarray(res.hr.on_site), np.asarray(hr.on_site))
    f = next(f for f in res.flags if f["flag"] == "polar_not_converged")
    assert "NOT applied" in f["note"]
    assert "not applied: the field did not converge" in res.summary()


def test_diverging_field_stops_early():
    """the self-consistency stops, unconverged, as soon as the potential grows far beyond the bare field"""
    from tailwater import polar as PL
    atoms, hr, _ = P.slab(n=10, d1=1.0, delta=1.0, t1=1.2, t2=0.6, txy=0.2)
    nrm, A, L = PL.stacking_frame(atoms.cell, 2)
    s = np.mod(atoms.positions @ nrm, L)
    aoo = np.arange(len(atoms))
    kp = [[0.0, 0.0, 0.0]]
    Z = PL.zval_of(atoms.get_chemical_symbols(), P.ZV)
    Es, Ps = PL.atom_weights(hr, aoo, len(atoms), kp)
    n0 = PL.electron_counts(Es, Ps, PL.chemical_potential(Es, Z.sum()), 0.0)
    zg = np.arange(int(L / 0.05)) * 0.05
    sheets = [(float(s.max()) + 0.5, 0.5), (float(s.min()) - 0.5, -0.5)]
    out = PL._self_consistent(hr, aoo, len(atoms), kp, s, L, A, zg, sheets, Z.sum(), n0, "isolated",
                              float(np.mod(s.max() + 5.0, L)), 0.15, 0.3, 0.5, 10, 2e-4, 300, "numpy", False,
                              span_cap=1.0)
    conv, nit, status = out[3], out[4], out[6]
    assert not conv and nit == 1 and status.startswith("diverged")


def test_one_interface_per_boundary_plane():
    """long_range recognises planar layers and merges the contact patches of a patchy boundary into one interface
    (each patch used to be an interface with its own step and cells)."""
    atoms, hm, ht, info = T.patchy_superlattice()
    zv = {"Mg": 1.0, "O": 0.0, "Ca": 1.0, "S": 0.0}
    lo = dict(neutrality_opts=dict(n_occ=hm.num_wann // 2))
    res = long_range(hm, atoms, labels=info["material"], zval=zv, polar=False, lineup_opts=lo, **KW)
    assert res.geometry["planar"] and res.geometry["axis"] == 2
    assert res.lineup is not None and len(res.lineup.interfaces) == 2
    assert not any(f["flag"] in ("not_converged", "alignment_failed") for f in res.flags)


def test_summary_lists_interface_steps_when_they_do_not_close():
    """With inconsistent steps around a loop the offset is interface-specific: summary() lists every interface's
    step and residual, and prints the flag's message, not only its name."""
    atoms, hm, ht, info = T.superlattice(perturb=("C", "A", 0.6))
    res = long_range(hm, atoms, reference="MgO", steps="frozen", polar=False, **KW)
    assert any(f["flag"] == "loop_closure" for f in res.flags)
    s = res.summary()
    assert s.count("  interface ") == len(res.lineup.interfaces) == 3
    assert "flag: loop_closure — interface steps are not transitive" in s
