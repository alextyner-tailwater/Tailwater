"""Zero-field potential lineup (tailwater.lineup) against toy heterostructures with a planted,
exactly known gauge drift (see lineup_toys.py).

The drift is what a nearsighted model does: correct alignment within ``d0`` of an interface,
relaxation to each material's own zero beyond it. A correct lineup must add ``-drift`` back to
every insulating atom (up to a constant when no metal fixes the Fermi level), whatever the
geometry — planar, periodic loop, radial wire, embedded particle.
"""
import json

import numpy as np
import pytest

import lineup_toys as T
from tailwater.lineup import ZeroFieldLineup, lineup_ensemble

KW = dict(device="numpy", verbose=False)


def _errors(res, info, ref=None):
    """shift + drift on insulating atoms, minus the constant a non-metal reference keeps."""
    ins = np.array([T.MATERIALS[m]["kind"] == "ionic" for m in info["material"]])
    const = 0.0
    if ref is not None:
        d = res.domain(ref)
        deep = [c for c in res.cells if c.domain == d.index and
                (not np.isfinite(c.depth) or c.depth >= d.max_depth - 2.0)]
        const = float(np.mean([info["drift"][c.proj_atoms].mean() for c in deep]))
    return res.atom_shift[ins] + info["drift"][ins] - const, const


def _vb_error(res, const=0.0):
    out = {}
    for d in res.domains:
        if d.kind != "gapped":
            continue
        m = [k for k, v in T.MATERIALS.items() if v["kind"] == "ionic" and d.label == "".join(sorted(set(v["el"])))]
        out[d.label] = d.vb - T.vb_top(m[0]) - const
    return out


@pytest.fixture(scope="module")
def slab_result():
    atoms, hm, ht, info = T.slab()
    return ZeroFieldLineup(hm, atoms, reference="metal", **KW).run(), atoms, hm, info


def test_slab_recovers_planted_drift(slab_result):
    res, atoms, hm, info = slab_result
    assert res.converged
    assert [d.kind for d in res.domains].count("metal") == 1
    err, _ = _errors(res, info)
    assert abs(err.mean()) < 0.1 and np.abs(err).max() < 0.25
    for lab, e in _vb_error(res).items():
        assert abs(e) < 0.15, (lab, e)
    assert res.closure_rms < 1e-6                         # a tree: solved exactly


def test_two_contacts_agree():
    atoms, hm, ht, info = T.mim()
    res = ZeroFieldLineup(hm, atoms, reference="metal", **KW).run()
    err, _ = _errors(res, info)
    assert abs(err.mean()) < 0.1
    assert res.closure_rms < 0.05                          # both metal contacts imply the same level
    assert all(abs(e) < 0.15 for e in _vb_error(res).values())


def test_periodic_loop_without_metal():
    atoms, hm, ht, info = T.superlattice()
    res = ZeroFieldLineup(hm, atoms, reference="MgO", **KW).run()
    err, const = _errors(res, info, ref="MgO")
    assert abs(err.mean()) < 0.1 and np.abs(err).max() < 0.25
    assert res.closure_rms < 0.1 and not any(f["flag"] == "loop_closure" for f in res.flags)
    vb = _vb_error(res, const)
    assert all(abs(e) < 0.15 for e in vb.values()), vb
    assert "EF_minus_VB" not in next(iter(res.flat_band().values()))     # no Fermi level without a metal


def test_inconsistent_loop_is_flagged():
    atoms, hm, ht, info = T.superlattice(perturb=("C", "A", 0.6))
    res = ZeroFieldLineup(hm, atoms, reference="MgO", **KW).run()
    assert res.closure_rms > 0.1
    assert any(f["flag"] == "loop_closure" for f in res.flags)


def test_no_metal_falls_back_to_a_reference_domain():
    atoms, hm, ht, info = T.superlattice()
    res = ZeroFieldLineup(hm, atoms, reference="metal", **KW).run()
    assert any(f["flag"] == "no_metal_reference" for f in res.flags)
    assert sum(d.fixed for d in res.domains) == 1


def test_radial_wire():
    atoms, hm, ht, info = T.nanowire(nxy=12, radius=4.6)
    res = ZeroFieldLineup(hm, atoms, reference="metal", **KW).run()
    err, _ = _errors(res, info)
    assert abs(err.mean()) < 0.1
    assert all(abs(e) < 0.2 for e in _vb_error(res).values())


def test_embedded_particle():
    atoms, hm, ht, info = T.inclusion(n=10, radius=4.6)
    res = ZeroFieldLineup(hm, atoms, reference="metal", kgrid=(2, 2, 2), **KW).run()
    kinds = {d.label: d.kind for d in res.domains}
    assert sorted(kinds.values()) == ["gapped", "metal"]
    err, _ = _errors(res, info)
    assert abs(err.mean()) < 0.1
    assert all(abs(e) < 0.2 for e in _vb_error(res).values())


def test_labels_reproduce_auto_domains(slab_result):
    res, atoms, hm, info = slab_result
    lab = ZeroFieldLineup(hm, atoms, reference="metal", labels=info["material"], **KW).run()
    assert np.allclose(lab.atom_shift, res.atom_shift, atol=1e-8)


def test_split_label_keeps_its_name_after_merge(slab_result):
    """a stray one-atom piece of a label is merged away; the surviving piece keeps the plain label"""
    res0, atoms, hm, info = slab_result
    lab = np.array(info["material"], dtype=object)
    lab[np.where(lab == "B")[0][-1]] = "A"                  # one B site far from A, labelled A
    res = ZeroFieldLineup(hm, atoms, reference="metal", labels=lab.astype(str), **KW).run()
    assert sorted(d.label for d in res.domains) == ["A", "B", "M"]


def test_minority_anions_do_not_switch_the_band_reference():
    """Two O inside a covalent (Si) region next to an interface, like an O bridging a substrate Si-Si
    bond. The domain stays covalent: every cell is referenced on its Si atoms. Referencing the anchor
    cell on the two O instead (their band sits eV away) mis-states the interface step."""
    atoms, hm, ht, info = T.slab_minority_anions()
    res = ZeroFieldLineup(hm, atoms, reference="metal", **KW).run()
    assert sorted(d.label for d in res.domains) == ["Cu", "MgO", "Si"]
    sym = np.array(atoms.get_chemical_symbols())
    si = res.domain("Si").index
    assert not any((sym[c.proj_atoms] == "O").any() for c in res.cells if c.domain == si)
    err, _ = _errors(res, info)
    assert abs(err.mean()) < 0.1 and np.abs(err).max() < 0.15
    # the old rule (any anion makes a domain ionic) references the anchor cell on the two O
    old = ZeroFieldLineup(hm, atoms, reference="metal", ionic_fraction=1e-9, **KW).run()
    e_old, _ = _errors(old, info)
    assert np.abs(e_old).max() > 2 * np.abs(err).max()


def test_rigid_joint_zone_recovers_planted_drift():
    atoms, hm, ht, info = T.slab()
    res = ZeroFieldLineup(hm, atoms, reference="metal", joint_zone="rigid", **KW).run()
    assert res.converged
    err, _ = _errors(res, info)
    assert abs(err.mean()) < 0.1 and np.abs(err).max() < 0.25


def test_interface_chemistry_is_kept_by_the_rigid_joint_zone():
    """+0.8 eV on the first A plane at the A|B interface, in the TRUE Hamiltonian too: interface chemistry,
    not drift. The rigid joint zone keeps it; flattening every cell reads it as potential and carries the
    error into the next domain."""
    atoms, hm, ht, info = T.slab_interface_chemistry()
    rigid = ZeroFieldLineup(hm, atoms, reference="metal", joint_zone="rigid", **KW).run()
    err, _ = _errors(rigid, info)
    assert abs(err.mean()) < 0.15 and np.abs(err).max() < 0.3
    cells = ZeroFieldLineup(hm, atoms, reference="metal", joint_zone="cells", **KW).run()
    e_c, _ = _errors(cells, info)
    assert np.abs(e_c).max() > 2 * np.abs(err).max()


@pytest.mark.parametrize("builder", ["slab", "slab_interface_chemistry", "nanowire"])
def test_onsite_reference_is_exact_where_the_drift_is_on_site(builder):
    """edge="onsite": the drift lives in the on-site energies, so reading it there and flattening like atoms
    (rigid joint zones, fine cells) recovers it without any spectrum."""
    atoms, hm, ht, info = (T.nanowire(nxy=12, radius=4.6) if builder == "nanowire" else getattr(T, builder)())
    res = ZeroFieldLineup(hm, atoms, reference="metal", edge="onsite", joint_zone="rigid", cell_width=0.5,
                          min_cell_proj=2, **KW).run()
    assert res.converged and len(res.history) <= 2                      # exact in one pass
    err, _ = _errors(res, info)
    assert abs(err.mean()) < 0.02 and np.abs(err).max() < 0.05


def test_centroid_is_the_robust_reference(slab_result):
    """a threshold band top is pushed up by gap-state tails next to an interface; the centroid is not"""
    res, atoms, hm, info = slab_result
    top = ZeroFieldLineup(hm, atoms, reference="metal", edge="top", **KW).run()
    e_c, _ = _errors(res, info)
    e_t, _ = _errors(top, info)
    assert np.abs(e_c).mean() < np.abs(e_t).mean()


def test_frozen_and_self_consistent_steps_agree(slab_result):
    res, atoms, hm, info = slab_result
    sc = ZeroFieldLineup(hm, atoms, reference="metal", steps="self_consistent", **KW).run()
    assert abs((sc.atom_shift - res.atom_shift).mean()) < 0.05


def test_result_object(slab_result, tmp_path):
    res, atoms, hm, info = slab_result
    # the aligned Hamiltonian is the input plus the reported on-site shifts, hoppings untouched
    assert np.allclose(res.hr.on_site, hm.on_site + res.orbital_shift)
    assert np.array_equal(res.hr.vals, hm.vals)
    rep = res.report()
    json.dumps(rep)                                        # JSON-serialisable
    fb = res.flat_band()
    assert set(fb) == {"CaS", "MgO"} and "EF_minus_VB" in fb["MgO"]
    assert isinstance(res.summary(), str) and "MgO" in res.summary()
    out = res.save(str(tmp_path / "lineup"))
    for f in ("lineup_hr.npz", "lineup_report.json", "lineup_data.npz", "lineup_profile.png", "lineup_map.png"):
        assert (tmp_path / "lineup" / f).exists(), f
    ens = lineup_ensemble([res, res])
    assert ens["MgO"]["n"] == 2 and ens["MgO"]["sd"] == 0.0


def test_imposed_valence_band_steps_are_reproduced_exactly():
    """steps={(a, b): VB_b - VB_a} (e.g. from a small DFT interface): the reported valence-band maxima follow the
    imposed steps exactly, whatever the model's own steps were."""
    atoms, hm, ht, info = T.slab()
    labels = {T.MATERIALS[m]["el"]: m for m in ("A", "B")}
    res0 = ZeroFieldLineup(hm, atoms, reference="metal", **KW).run()
    names = {d.label for d in res0.domains if d.kind == "gapped"}
    la = next(n for n in names if n == "".join(sorted(set(T.MATERIALS["A"]["el"]))))
    lb = next(n for n in names if n == "".join(sorted(set(T.MATERIALS["B"]["el"]))))
    lm = next(d.label for d in res0.domains if d.kind == "metal")
    imposed = {(lm, la): -1.0, (la, lb): -1.2}
    res = ZeroFieldLineup(hm, atoms, reference="metal", steps=imposed, neutrality_opts=dict(n_occ=hm.num_wann // 2),
                          **KW).run()
    assert abs(res.domain(la).vbm - (-1.0)) < 1e-6
    assert abs(res.domain(lb).vbm - res.domain(la).vbm - (-1.2)) < 1e-6
    off = res.vbm_offsets()
    assert (off.get(f"{la}|{lb}") or -off[f"{lb}|{la}"]) == pytest.approx(-1.2, abs=1e-6)


def test_neutrality_steps_align_charge_neutrality_levels():
    """pinning=0: every insulator's branch point sits at the metal's Fermi level. The toy insulators are symmetric
    two-band models, so their branch point is mid-gap and each valence-band maximum lands at -delta."""
    atoms, hm, ht, info = T.slab()
    res = ZeroFieldLineup(hm, atoms, reference="metal", steps="neutrality", pinning=0.0,
                          neutrality_opts=dict(n_occ=hm.num_wann // 2), **KW).run()     # one orbital per site, half filled
    assert res.neutrality is not None and res.converged
    for d in res.domains:
        if d.kind != "gapped":
            continue
        m = next(k for k, v in T.MATERIALS.items() if d.label == "".join(sorted(set(v["el"]))))
        assert d.vbm == pytest.approx(-T.MATERIALS[m]["delta"], abs=0.12)


def test_metals_are_referenced_at_their_own_fermi_level():
    """the metal's model zero is arbitrary (a strained or thin slab sits off the bulk convention): moving the metal's
    on-site energies rigidly must not move the aligned insulators relative to the Fermi level of the result"""
    from tailwater.neutrality import fermi_level
    atoms, hm, ht, info = T.slab()
    sym = np.array(atoms.get_chemical_symbols())
    n_occ = hm.num_wann // 2
    kw = dict(reference="metal", steps="neutrality", pinning=0.0, zval={"Cu": 0.5},
              neutrality_opts=dict(n_occ=n_occ), **KW)
    moved = hm.__class__(hm.num_wann, np.where(sym == "Cu", 0.5, 0.0) + np.asarray(hm.on_site, float), hm.rows,
                         hm.cols, hm.Rs, hm.vals, cell=hm.cell, positions=hm.positions)

    def barrier(res):                   # VBM of every insulator relative to the Fermi level of the aligned model
        ef = fermi_level(res.hr, [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]], n_occ)
        return {d.label: d.vbm - ef for d in res.domains if d.kind == "gapped"}, ef
    ref, ef0 = barrier(ZeroFieldLineup(hm, atoms, **kw).run())
    res = ZeroFieldLineup(moved, atoms, **kw).run()
    assert next(iter(res.metal_fermi_shift.values())) == pytest.approx(-0.5, abs=0.05)
    new, ef1 = barrier(res)
    assert abs(ef1) < 0.1
    for lab in ref:
        assert new[lab] == pytest.approx(ref[lab], abs=0.05), lab
    old, ef_old = barrier(ZeroFieldLineup(moved, atoms, metal_fermi_zero=False, **kw).run())
    assert ef_old == pytest.approx(0.5, abs=0.1)                  # without it, E_F is not the zero the steps assume
    assert all(abs(old[lab] - ref[lab]) > 0.3 for lab in ref)


def test_band_edges_do_not_depend_on_where_the_fermi_level_falls():
    """a layer's VBM/CBM are its own band edges even when the model's Fermi level cuts through one of its bands (a
    thin film whose band edge sits at E_F used to report the next state across E_F as its CBM)"""
    from tailwater.neutrality import group_levels
    atoms, hm, ht, info = T.build((4, 4, 4), lambda i, j, k: "A", drift=False)
    vb = T.vb_top("A")
    cb = vb + 2 * T.MATERIALS["A"]["delta"]
    g = {"A": np.arange(len(atoms))}
    for e_f, how in ((0.5 * (vb + cb), "fermi_split"), (vb - 0.05, "gap_search"), (cb + 0.05, "gap_search")):
        r = group_levels(ht, np.arange(len(atoms)), atoms.get_chemical_symbols(), g, [[0.0, 0.0, 0.0]],
                         n_occ=len(atoms) // 2, e_f=e_f)["A"]
        assert r["edges"] == how, (e_f, r)
        assert r["vbm"] == pytest.approx(vb, abs=1e-9) and r["cbm"] == pytest.approx(cb, abs=1e-9), (e_f, r)


def test_metallic_compound_with_a_deep_dip_is_a_metal():
    """a metallic compound whose DOS dips far below its Fermi level is a metal: only a gap near the domain's own zero
    makes it gapped (amorphous TiSi was classified gapped from an s-p dip 5.6 eV down, so its contact had no metal)"""
    T.MATERIALS["X"] = dict(kind="ionic", el=("Ti", "Si"), c=3.0, delta=1.0)   # bands [-3.1, 2.0], [4.0, 9.1]
    try:
        atoms, hm, ht, info = T.build((4, 4, 14), lambda i, j, k: "X" if k < 6 else "A",
                                      periodic=(True, True, False), vacuum=12.0, drift=False)
        res = ZeroFieldLineup(ht, atoms, reference="metal", metal_fermi_zero=False, **KW).run()
        kinds = {d.label: d.kind for d in res.domains}
        assert kinds == {"Ti": "metal", "MgO": "gapped"}, kinds
    finally:
        del T.MATERIALS["X"]


def test_contact_patches_on_one_plane_are_one_interface():
    """A weakly bonded boundary that touches at isolated sites is one interface per boundary plane with
    ``stack_axis`` (set by long_range for planar layers), not one per contact patch."""
    atoms, hm, ht, info = T.patchy_superlattice()
    lab = info["material"]
    per_patch = ZeroFieldLineup(hm, atoms, labels=lab, **KW)
    per_patch._detect_domains()
    per_plane = ZeroFieldLineup(hm, atoms, labels=lab, stack_axis=2, **KW)
    per_plane._detect_domains()
    assert len(per_patch.interfaces) == 3                            # the full boundary plane + two patches
    assert len(per_plane.interfaces) == 2                            # one interface per boundary plane
    full_a, *patches = per_patch.interfaces                          # the full plane comes first in both
    full_b, merged = per_plane.interfaces
    assert full_b.n_bonds == full_a.n_bonds and set(full_b.atoms) == set(full_a.atoms)
    assert merged.n_bonds == sum(f.n_bonds for f in patches)
    assert set(merged.atoms) == set(np.concatenate([f.atoms for f in patches]))
