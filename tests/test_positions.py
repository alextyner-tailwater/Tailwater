"""Orbital positions must reach tbmodels as REDUCED coordinates.

`SparseHR.positions` is Cartesian (Angstrom) and tbmodels documents `pos` as
"positions of the orbitals, in reduced coordinates". Both were handed over
verbatim, so every Wannier centre came out wrong — up to 14.7 A on a 33 A cell.
Eigenvalues are invariant under it (tbmodels' _map_to_uc rewrites the hoppings
to match whatever it wrapped), which is why band structures never showed it;
what it breaks is everything that reads the centres: WannierBerri Berry
curvature / AHC / SHC, and `convention=1`.

A "positions are inside [0,1)" check does NOT catch this — _map_to_uc wraps the
bogus Cartesian numbers into the cell too. The test has to compare the centres
themselves, modulo a lattice translation.
"""
import numpy as np
import pytest

from tailwater.sparse import SparseHR

tbmodels = pytest.importorskip("tbmodels")

# Deliberately skewed and anisotropic: a cubic cell would hide an a1/a2 mix-up.
CELL = np.array([[3.0, 0.0, 0.0],
                 [1.5, 2.6, 0.0],
                 [0.0, 0.0, 10.0]])
FRAC = np.array([[0.10, 0.20, 0.30],
                 [0.50, 0.50, 0.00],
                 [0.90, 0.10, 0.75]])


def _model():
    cart = FRAC @ CELL
    rng = np.random.default_rng(3)
    rows, cols, Rs, vals = [], [], [], []
    for R in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        for i in range(3):
            for j in range(3):
                rows.append(i); cols.append(j); Rs.append(R)
                vals.append(complex(rng.normal(), rng.normal()))
    return SparseHR(3, rng.normal(size=3), rows, cols,
                    np.array(Rs), np.array(vals), cell=CELL, positions=cart), cart


def _centre_error(pos_reduced, cart, cell):
    """Max |difference| in Angstrom, modulo a lattice translation."""
    d = (np.asarray(pos_reduced) @ cell - cart) @ np.linalg.inv(cell)
    return float(np.abs((d - np.round(d)) @ cell).max())


def test_to_tbmodels_positions_are_reduced():
    shr, cart = _model()
    m = shr.to_tbmodels()
    assert _centre_error(m.pos, cart, CELL) < 1e-9, "Wannier centres are not the stored ones"
    # and they really are reduced, not the Cartesian numbers passed through
    assert np.abs(np.asarray(m.pos) - FRAC).max() < 1e-9


def test_to_tbmodels_preserves_the_spectrum():
    """The position convention must not move a single eigenvalue."""
    shr, _ = _model()
    m = shr.to_tbmodels()
    for k in [(0, 0, 0), (0.25, 0.1, 0.0), (0.13, 0.27, 0.11)]:
        a = np.linalg.eigvalsh(shr.Hk(np.array(k)).toarray())
        b = np.linalg.eigvalsh(m.hamilton(k))
        assert np.abs(a - b).max() < 1e-10


def test_hdf5_round_trip_keeps_the_centres():
    import tempfile, os
    shr, cart = _model()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.hdf5")
        shr.to_hdf5(p)
        back = tbmodels.Model.from_hdf5_file(p)
    assert _centre_error(back.pos, cart, CELL) < 1e-9


def test_reduced_positions_helper_round_trips():
    from tailwater.hr_export import _reduced_positions
    cart = FRAC @ CELL
    assert np.abs(np.asarray(_reduced_positions(cart, CELL)) - FRAC).max() < 1e-12
    assert _reduced_positions(np.zeros((0, 3)), CELL) == []


def test_no_cell_falls_back_without_crashing():
    """No stored lattice: reduced == cartesian (identity cell), and it must not raise."""
    cart = FRAC @ CELL
    shr = SparseHR(3, np.zeros(3), [0], [1], np.array([[1, 0, 0]]),
                   np.array([1 + 0j]), cell=None, positions=cart)
    m = shr.to_tbmodels(uc=None)
    assert np.abs(np.asarray(m.pos) - (cart - np.floor(cart))).max() < 1e-9
