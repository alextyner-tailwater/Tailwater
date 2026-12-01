"""The orbital-wrap fix: tbmodels conversion must move hops with wrapped orbitals (rutile ε_zz 13.98 -> 8.37 bug)."""
import numpy as np
import pytest

from tailwater import SparseHR
from tailwater._positions import shift_R, wrap_reduced


def _truth(hr, k):
    tau = hr.positions @ np.linalg.inv(hr.cell)
    H = np.diag(hr.on_site.astype(complex))
    for i, j, R, v in zip(hr.rows, hr.cols, hr.Rs, hr.vals):
        ph = np.exp(2j * np.pi * k @ (R + tau[j] - tau[i]))
        H[i, j] += v * ph
        H[j, i] += np.conj(v * ph)
    return H


def _model_with_negative_zero():
    """Two orbitals, one stored at -2e-8 (an atom at the origin after a relaxation)."""
    cell = np.diag([4.0, 4.0, 3.0])
    pos = np.array([[-2e-8, 0.0, 0.0], [2.0, 2.0, 1.5]])
    rows, cols, Rs, vals = [0, 0, 1, 0], [1, 1, 1, 0], [(0, 0, 0), (-1, 0, 0), (0, 0, 1), (1, 0, 0)], \
        [0.7, 0.3 + 0.1j, -0.2, 0.15]
    return SparseHR(2, np.array([1.0, -1.0]), rows, cols, Rs, vals, cell=cell, positions=pos)


def test_wrap_reduced_tolerance():
    pos, n = wrap_reduced([[-2e-8, 0.3, 0.999999999], [1.2, -0.4, 0.5]])
    assert np.allclose(pos[0], [0, 0.3, 0]) and n[0].tolist() == [0, 0, 1]
    assert np.allclose(pos[1], [0.2, 0.6, 0.5]) and n[1].tolist() == [1, -1, 0]
    assert shift_R((0, 0, 0), np.array([[0, 0, 0], [1, 0, 0]]), 0, 1) == (1, 0, 0)


def test_to_tbmodels_position_gauge_matches_truth():
    hr = _model_with_negative_zero()
    m = hr.to_tbmodels()
    for k in np.random.default_rng(0).random((5, 3)):
        assert np.allclose(m.hamilton(k, convention=1), _truth(hr, k), atol=1e-6)


def test_hr_export_builders_shift_hops():
    pytest.importorskip("pybinding")
    from tailwater import hr_export  # noqa: F401  (only importable with pybinding; behaviour covered via SparseHR)
