"""Transport helpers (WannierBerri, KPM) and the NEGF Device."""
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

from tailwater import transport as T
from tailwater.negf import G0_SIEMENS, Device, current, layer_potentials, transport_matrix

from tb_toys import chain_1d, cubic_s, cubic_semiconductor, haldane, square_lattice

E2_OVER_H = 3.874045865e-5          # S


# ------------------------------------------------------------------ WannierBerri helpers
def test_calculator_table_complete():
    assert set(T.WB_CALCULATORS) == {"dos", "cumdos", "ohmic", "ahc", "shc", "hall", "bcd", "nldrude", "optcond", "eps",
                                     "shc_dyn", "shift", "injection"}
    assert all(k in T.GRID_DEFAULTS for k in T.WB_CALCULATORS)


def test_chemical_potential_and_suggest_grid():
    mu, gap = T.chemical_potential(cubic_semiconductor())
    assert abs(mu - 1.0) < 1e-9 and abs(gap - 2.0) < 1e-9
    assert T.chemical_potential(cubic_s()) == (0.0, 0.0)
    g = T.suggest_grid(haldane(), "ahc", vacuum_axes=[2])
    assert g["nk"][2] == 1 and g["adpt"] == 2 and "Efermi" in g
    g2 = T.suggest_grid(cubic_semiconductor(), "optcond", vacuum_axes=[])
    assert g2["omega"][1] >= 6.0


def test_wannierberri_ahc_haldane_chern_one():
    pytest.importorskip("wannierberri")
    h = haldane()
    mu, gap = T.chemical_potential(h, vacuum_axes=[2])
    r = T.run_wannierberri(h, "ahc", nk=(48, 48, 1), Efermi=np.array([mu]))
    sxy = r.data[0, 2]
    assert abs(abs(sxy) - E2_OVER_H / 15e-8) < 0.5            # |C| = 1: e^2/h / c, c = 15 Angstrom
    assert r.unit == "S/cm" and r.xaxis == "Ef"
    r.plot()


def test_wannierberri_dos_and_eps():
    pytest.importorskip("wannierberri")
    r = T.run_wannierberri(cubic_s(), "dos", nk=(16, 16, 16), Efermi=np.linspace(-1, 1, 5))
    assert abs(r.data.ravel()[2] - 0.14) < 0.02                # simple-cubic DOS at the band centre (t = 1)
    e = T.run_wannierberri(cubic_semiconductor(), "eps", nk=(8, 8, 8), omega=np.array([0.2, 0.4]), mu=1.0)
    assert e.data.shape == (2, 3, 3) and np.allclose(e.data[:, 0, 0].real, 1.0, atol=1e-6)   # no interband matrix el.
    d = e.as_dict()
    assert d["complex"] and len(d["re"]) == 2


def test_kpm_conductivity_runs_and_is_symmetric():
    k = T.kpm_conductivity(cubic_s(), kind="dc", nk=3, moments=128, energies=(-1, 1, 5))
    assert k.data.shape == (5,) and np.all(k.data >= 0) and np.allclose(k.data, k.data[::-1], rtol=1e-4)
    o = T.kpm_conductivity(cubic_semiconductor(), kind="optical", nk=3, moments=128, omega=np.array([0.5, 1.0]),
                           mu=1.0)
    assert o.xaxis == "omega" and o.data.shape == (2,)
    from tailwater import SparseHR
    with pytest.raises(ValueError):
        T.kpm_conductivity(SparseHR(1, [0.0], [], [], np.zeros((0, 3)), []))


# ------------------------------------------------------------------ NEGF
def test_transport_matrix_axis():
    M = transport_matrix(axis=0)
    assert M[2].tolist() == [1, 0, 0] and np.linalg.det(M) > 0
    with pytest.raises(ValueError):
        transport_matrix()


def test_chain_transmission_is_one_inside_the_band():
    pytest.importorskip("kwant")                 # the default NEGF engine (conda-forge extra)
    d = Device(chain_1d(t=1.0), axis=0, n_device=6, periodic=(False, False))
    r = d.transmission(np.array([-2.5, -1.5, 0.0, 1.5, 2.5]))
    assert np.allclose(r["T"], [0, 1, 1, 1, 0], atol=1e-8) and r["reciprocity"] < 1e-8
    assert abs(r["conductance_S"] / G0_SIEMENS - 1) < 1e-6 and r["current_A"] is None
    assert "principal layer" in repr(d)


def test_gate_barrier_suppresses_transmission():
    pytest.importorskip("kwant")                 # the default NEGF engine (conda-forge extra)
    d = Device(chain_1d(t=1.0), axis=0, n_device=10, periodic=(False, False)).set_gate(5.0, 0.3, 0.7)
    assert d.transmission(np.array([0.0]))["T"][0] < 1e-3


def test_bias_current_and_potentials():
    pytest.importorskip("kwant")                 # the default NEGF engine (conda-forge extra)
    d = Device(chain_1d(t=1.0), axis=0, n_device=8, periodic=(False, False)).set_bias(0.2)
    u = d.potentials()
    assert u.shape == (8, 1) and u[0, 0] > u[-1, 0]
    r = d.transmission(np.linspace(-0.5, 0.5, 101))
    I = d.current(r)
    assert I > 0 and abs(I - r["current_A"]) < 1e-15
    assert abs(current(np.linspace(-1, 1, 11), np.ones(11), 0.0)) < 1e-18
    lp = layer_potentials(4, 1, 2, disorder=1.0, seed=1)
    assert lp.shape == (4, 2) and np.ptp(lp) > 0


def test_square_lattice_modes_and_disorder():
    pytest.importorskip("kwant")                 # the default NEGF engine (conda-forge extra)
    d = Device(square_lattice(), axis=0, n_device=4, periodic=(True, False), nk=40)
    T0 = d.transmission(np.array([0.0]))["T"][0]
    assert 0.9 < T0 <= 1.0 + 1e-9
    dd = Device(square_lattice(), axis=0, n_device=12, periodic=(True, False), nk=20).set_disorder(3.0, seed=2)
    assert dd.transmission(np.array([0.0]))["T"][0] < T0


def test_current_map_kwant(tmp_path):
    pytest.importorskip("kwant")
    d = Device(chain_1d(t=1.0), axis=0, n_device=5, periodic=(False, False))
    info = d.current_map(0.0, tmp_path / "map.png")
    assert (tmp_path / "map.png").exists() and info["modes"] >= 1


@pytest.mark.parametrize("name", sorted(T.WB_CALCULATORS))
def test_every_wannierberri_preset_runs(name):
    pytest.importorskip("wannierberri")
    from tb_toys import haldane as hal
    hr = cubic_s(nspin=2) if "shc" in name else (hal(M=0.2) if name not in ("dos", "cumdos", "ohmic") else cubic_s())
    nk = (16, 16, 1) if hr.num_wann == 2 and name not in ("dos", "cumdos", "ohmic") else (8, 8, 8)
    r = T.run_wannierberri(hr, name, nk=nk, Efermi=np.linspace(-0.5, 0.5, 5), omega=np.linspace(0.5, 4, 6), mu=0.0)
    assert np.all(np.isfinite(r.data)) and r.unit == T.WB_CALCULATORS[name][4]


def test_spin_hall_kane_mele_quantised():
    pytest.importorskip("wannierberri")
    from tailwater import SparseHR
    up, dn = haldane(phi=np.pi / 2), haldane(phi=-np.pi / 2)
    rows, cols, Rs, vals = [], [], [], []
    for s, h in ((0, up), (1, dn)):                        # spinor ordering: 2 * spatial + spin
        rows += list(2 * h.rows + s); cols += list(2 * h.cols + s); Rs += list(h.Rs); vals += list(h.vals)
    km = SparseHR(4, np.repeat(up.on_site, 2), rows, cols, np.array(Rs), np.array(vals), cell=up.cell,
                  positions=np.repeat(up.positions, 2, axis=0))
    mu, _ = T.chemical_potential(km, vacuum_axes=[2])
    shc = T.run_wannierberri(km, "shc", nk=(48, 48, 1), Efermi=np.array([mu])).data[0, 0, 1, 2]
    ahc = T.run_wannierberri(km, "ahc", nk=(48, 48, 1), Efermi=np.array([mu])).data[0]
    assert abs(abs(shc) - E2_OVER_H / 15e-8) < 0.5 and np.allclose(ahc, 0, atol=1e-6)
