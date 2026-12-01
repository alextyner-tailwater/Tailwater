"""Band structures (fat bands), DOS, effective masses, Fermi surfaces, results files."""
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

from tailwater.bands import BandsResult, DOSResult, band_structure, dos, plot_bands
from tailwater.conventions import HBAR2_OVER_ME
from tailwater.fermi_surface import fermi_surface
from tailwater.masses import band_extrema, effective_masses
from tailwater.results import load_result, save_result

from tb_toys import ase_cubic, cubic_s, cubic_semiconductor, square_lattice


def test_band_structure_nodes_array_and_gap():
    hr = cubic_semiconductor()
    nodes = [("Γ", [0, 0, 0]), ("X", [0.5, 0, 0])]
    r = band_structure(hr, path=nodes, density=30)
    assert r.energies.shape[1] == 2 and r.ticks[0][1] == "Γ"
    g = r.gap()
    assert abs(g["gap"] - 2.0) < 1e-9 and g["direct"] and not g["metal"]
    arr = band_structure(hr, path=np.array([[0, 0, 0], [0.25, 0, 0], [0.5, 0, 0]]))
    assert arr.x[-1] > 0 and arr.energies.shape == (3, 2)
    with pytest.raises(ValueError):
        band_structure(hr, path="auto")


def test_band_structure_auto_projected_and_plot(tmp_path):
    pytest.importorskip("seekpath")
    hr = cubic_semiconductor()
    r = band_structure(hr, structure=ase_cubic(), project="shell")
    assert r.groups == ["s", "p"] and np.allclose(r.weights.sum(0), 1.0)
    ax = r.plot(fat=True)
    plot_bands([r, r], ax=ax)
    p = r.to_csv(tmp_path / "b.csv")
    assert np.loadtxt(p, delimiter=",", skiprows=1).shape[1] == 4 + 2
    f = r.save(tmp_path / "bands.json")
    back = load_result(f)
    assert isinstance(back, BandsResult) and np.allclose(back.energies, r.energies)


def test_band_structure_near_fermi_path():
    hr = cubic_s()
    r = band_structure(hr, path=[("Γ", [0, 0, 0]), ("X", [0.5, 0, 0])], near_fermi=False)
    assert r.energies.shape[1] == 1
    # shift-invert needs at least 3 orbitals
    big = cubic_semiconductor()
    with pytest.raises(Exception):
        band_structure(big, path=[("Γ", [0, 0, 0]), ("X", [0.5, 0, 0])], near_fermi=True, n_bands=1)


def test_dos_total_projected_gaussian(tmp_path):
    d = dos(cubic_s(), mesh=16, emin=-7, emax=7, n_e=701)
    assert abs(d.electrons_below(7.0) - 1.0) < 1e-6
    g = dos(cubic_s(), mesh=12, emin=-7, emax=7, n_e=701, smearing="gaussian", sigma=0.1)
    assert abs(g.electrons_below(7.0) - 1.0) < 2e-3
    p = dos(cubic_semiconductor(), mesh=10, emin=-6, emax=8, n_e=701, project="shell")
    assert np.abs(p.pdos.sum(0) - p.dos).max() < 1e-8 and p.groups == ["s", "p"]
    pg = dos(cubic_semiconductor(), mesh=6, emin=-6, emax=8, n_e=701, project="shell", smearing="gaussian")
    assert np.abs(pg.pdos.sum(0) - pg.dos).max() < 1e-8
    p.plot()
    p.to_csv(tmp_path / "d.csv")
    assert isinstance(load_result(p.save(tmp_path / "d.json")), DOSResult)


def test_effective_masses_exact():
    hr = cubic_semiconductor(t=0.5, a=3.0)
    m_exp = HBAR2_OVER_ME / (2 * 0.5 * 9.0)
    pytest.importorskip("seekpath")
    r = effective_masses(hr, structure=ase_cubic())
    vbm, cbm = r.points
    assert abs(r.gap - 2.0) < 1e-6
    for row in cbm["directional"]:
        assert abs(row["masses"][0]["m"] - m_exp) < 2e-3
    assert abs(vbm["tensor"]["m_dos"] - m_exp) < 2e-3
    assert "CBM" in r.summary()
    r2 = effective_masses(hr, k=[0, 0, 0], band=1)
    assert abs(r2.points[0]["directional"][0]["masses"][0]["m"] - m_exp) < 2e-3
    with pytest.raises(ValueError):
        effective_masses(hr, k=[0, 0, 0])


def test_band_extrema_and_metal():
    ex = band_extrema(cubic_semiconductor())
    assert abs(ex["gap"] - 2.0) < 1e-6 and ex["n_occ"] == 1
    with pytest.raises(ValueError):
        band_extrema(cubic_s())


def test_fermi_surface_3d_2d_bxsf(tmp_path):
    fs = fermi_surface(cubic_s(), n=12, level=-1.0)
    assert fs.dim == 3 and len(fs.bands) == 1 and len(fs.bands[0]["faces"]) > 100
    # every vertex is on the iso-surface within linear-interpolation error
    v = np.asarray(fs.bands[0]["verts"])
    E = -2 * np.cos(v * 3.0).sum(1)
    assert np.abs(E + 1.0).max() < 0.15
    p = fs.to_bxsf(tmp_path / "s.bxsf")
    assert "BANDGRID_3D" in open(p).read()
    fs.plot()
    fs2 = fermi_surface(square_lattice(), n=24, level=0.0, vacuum_axes=[2])
    assert fs2.dim == 2 and fs2.bands[0]["kind"] == "lines"
    fs2.plot()
    with pytest.raises(ValueError):
        fermi_surface(cubic_s(), n=8, level=-9.0)


def test_save_result_envelope_in_folder(tmp_path):
    f = save_result(tmp_path, "ldos", dict(a=1), label="x")
    import json
    env = json.loads(open(f).read())
    assert env["tailwater_result"] == 1 and env["source"] == "python" and "results" in f
    assert load_result(f) == ("ldos", dict(a=1))
    from tailwater.results import list_saved
    assert any(r.get("kind") == "ldos" for r in list_saved(tmp_path))


def test_save_result_never_overwrites(tmp_path):
    fs = [save_result(tmp_path, "surface", dict(i=i)) for i in range(3)]
    assert len(set(fs)) == 3 and all(load_result(f)[1]["i"] == i for i, f in enumerate(fs))
