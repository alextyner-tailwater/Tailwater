"""tailwater.structure: I/O, canonical wrapping, geometry, k-paths, surface frames."""
import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from tailwater import structure as S


def si():
    return Structure(Lattice.cubic(5.43), ["Si"] * 8,
                     [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0],
                      [.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]])


def graphene_slab(vac=15.0):
    a = 2.46
    lat = Lattice([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, vac]])
    return Structure(lat, ["C", "C"], [[0, 0, 0.5], [1 / 3, 2 / 3, 0.5]])


def test_conversions_and_read(tmp_path):
    st = si()
    at = S.to_ase(st)
    assert len(at) == 8 and S.to_pymatgen(at).composition.reduced_formula == "Si"
    p = tmp_path / "si.cif"
    st.to(filename=str(p))
    assert len(S.read(p)) == 8
    assert len(S.to_pymatgen(str(p))) == 8


def test_canonical_snaps_round_off_and_keeps_order():
    st = Structure(Lattice.cubic(4.0), ["Na", "Cl"], [[-2e-12, 0.0, 0.999999999999], [0.5, 1.25, -0.25]],
                   coords_are_cartesian=False)
    c = S.canonical(st)
    f = np.asarray(c.frac_coords)
    assert np.allclose(f[0], [0, 0, 0]) and np.allclose(f[1], [0.5, 0.25, 0.75])
    assert [s.specie.symbol for s in c] == ["Na", "Cl"]


def test_vacuum_classify_and_kmesh():
    assert S.vacuum_axes(si()) == []
    assert S.vacuum_axes(graphene_slab()) == [2]
    assert S.classify(graphene_slab())["kind"] == "slab"
    nk = S.default_kmesh(graphene_slab(), vacuum_axes_=[2])
    assert nk[2] == 1 and nk[0] >= 2


def test_assess_long_range_single_material():
    r = S.assess_long_range(si())
    assert r["level"] in ("not_needed", "unknown")
    assert "headline" in r


def test_pretty_label():
    assert S.pretty_label("GAMMA") == "Γ" and S.pretty_label("X_1") == "X₁" and S.pretty_label(r"$\Sigma$") == "Σ"


def test_kpath_bulk_and_slab():
    pytest.importorskip("seekpath")
    nodes = S.kpath(si())
    labels = [n["label"] for n in nodes]
    assert "Γ" in labels and "X" in labels
    slab = S.kpath(graphene_slab())
    assert all(abs(n["k"][2]) < 1e-9 for n in slab)
    assert any(n["label"] in ("K", "M") for n in slab)


def test_kpath_points_lengths():
    nodes = [dict(label="Γ", k=[0, 0, 0]), dict(label="X", k=[0.5, 0, 0]), dict(label="M", k=[0.5, 0.5, 0])]
    cell = np.eye(3) * 2.0
    k, x, ticks, breaks = S.kpath_points(nodes, cell, density=20)
    L1 = np.pi / 2.0                                  # |0.5 b1| with |b1| = 2 pi / 2
    assert abs(x[-1] - 2 * L1) < 1e-9 and ticks[0] == (0.0, "Γ") and ticks[-1][1] == "M"
    nodes2 = nodes + [dict(label="R", k=[0.5, 0.5, 0.5], jump=True)]
    _, _, t2, b2 = S.kpath_points(nodes2, cell)
    assert len(b2) == 1 and "|" in t2[-2][1]


def test_surface_frame_and_kpath():
    sq = Structure(Lattice.cubic(3.0), ["Po"], [[0, 0, 0]])
    fr = S.surface_frame(sq, (0, 0, 1), setting="input")
    assert fr["lattice"] == "square" and fr["cells_per_layer"] == 1 and [n["label"] for n in fr["path"]][1] == "X"
    hexa = Structure(Lattice.hexagonal(3.0, 5.0), ["Mg"], [[0, 0, 0]])
    fr2 = S.surface_frame(hexa, (0, 0, 1), setting="input")
    assert fr2["lattice"] == "hexagonal" and abs(fr2["gamma"] - 60) < 1e-6 or abs(fr2["gamma"] - 120) < 1e-6
    with pytest.raises(ValueError):
        S.surface_frame(sq, (0, 0, 0))


def test_conventional_to_input_miller_fcc_primitive():
    prim = Structure(Lattice([[0, 1.8, 1.8], [1.8, 0, 1.8], [1.8, 1.8, 0]]), ["Cu"], [[0, 0, 0]])
    m = S.conventional_to_input_miller((0, 0, 1), prim)
    # the conventional (001) plane normal must be parallel to the input-cell plane normal
    n_in = np.asarray(m, float) @ np.linalg.inv(prim.lattice.matrix).T
    assert abs(abs(n_in @ np.array([0, 0, 1.0])) / np.linalg.norm(n_in) - 1) < 1e-8
