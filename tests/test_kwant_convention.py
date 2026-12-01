"""to_kwant must give H(+k), on BOTH the sparse and the dense path.

The bug this pins: the sparse builder handed kwant ``H(R)`` where kwant's
``HoppingKind(R)`` value means ``<site+R|H|site>`` = ``H(-R)``, so the assembled
system was ``H(-k)``. On a time-reversal-symmetric model — which every SOC model
we serve is — the band energies are identical either way, so nothing downstream
complains; only eigenvector quantities (Berry curvature, AHC/SHC, Chern) flip
sign. The test therefore uses a deliberately TRS-BREAKING model, where
``eig H(k) != eig H(-k)`` and the two conventions are distinguishable.
"""
import numpy as np
import pytest

from tailwater.sparse import SparseHR

kwant = pytest.importorskip("kwant")


def _trs_breaking_model(seed=7, nw=3):
    """Random complex hops, identity lattice (so Cartesian == fractional)."""
    rng = np.random.default_rng(seed)
    Rs, rows, cols, vals = [], [], [], []
    for R in [(1, 0, 0), (0, 1, 0), (1, 1, 0), (2, 0, 0), (0, 0, 1)]:
        for i in range(nw):
            for j in range(nw):
                if rng.random() < 0.6:
                    Rs.append(R); rows.append(i); cols.append(j)
                    vals.append(complex(rng.normal(), rng.normal()))
    return SparseHR(nw, rng.normal(size=nw), rows, cols,
                    np.array(Rs), np.array(vals), cell=np.eye(3))


def _kwant_eigs(syst, k):
    from kwant import wraparound as wa
    fs = wa.wraparound(syst).finalized()
    H = fs.hamiltonian_submatrix(
        params=dict(k_x=2 * np.pi * k[0], k_y=2 * np.pi * k[1], k_z=2 * np.pi * k[2]),
        sparse=False)
    assert np.abs(H - H.conj().T).max() < 1e-12, "kwant H(k) is not hermitian"
    return np.linalg.eigvalsh(H)


def test_sparse_to_kwant_is_plus_k():
    shr = _trs_breaking_model()
    k = np.array([0.13, 0.27, 0.11])
    e_plus = np.linalg.eigvalsh(shr.Hk(k).toarray())
    e_minus = np.linalg.eigvalsh(shr.Hk(-k).toarray())
    # The fixture has to actually distinguish the two conventions, or this test
    # would pass no matter which one the builder used.
    assert np.abs(e_plus - e_minus).max() > 1e-3, "fixture is TRS-symmetric"

    syst, _lat = shr.to_kwant()
    e_kw = _kwant_eigs(syst, k)
    assert np.abs(e_kw - e_plus).max() < 1e-10, "sparse to_kwant is not H(+k)"
    assert np.abs(e_kw - e_minus).max() > 1e-3


def test_sparse_to_pb_is_plus_k():
    """Same defect, same fixture, the pybinding builder. pybinding is float32,
    hence the 1e-4 tolerance against a 3.17 eV convention difference."""
    pb = pytest.importorskip("pybinding")
    shr = _trs_breaking_model()
    k = np.array([0.13, 0.27, 0.11])
    e_plus = np.linalg.eigvalsh(shr.Hk(k).toarray())
    e_minus = np.linalg.eigvalsh(shr.Hk(-k).toarray())

    solver = pb.solver.lapack(pb.Model(shr.to_pb(), pb.translational_symmetry()))
    solver.set_wave_vector(2 * np.pi * k)          # identity cell: cartesian == 2*pi*frac
    e_pb = np.sort(solver.eigenvalues)
    assert np.abs(e_pb - e_plus).max() < 1e-4, "to_pb is not H(+k)"
    assert np.abs(e_pb - e_minus).max() > 1e-3


def test_sparse_and_dense_kwant_agree():
    tbmodels = pytest.importorskip("tbmodels")            # noqa: F841
    from tailwater import convert

    shr = _trs_breaking_model()
    k = np.array([0.13, 0.27, 0.11])
    sparse_syst, _ = shr.to_kwant()
    dense_syst = convert.to_kwant(shr.to_tbmodels())
    dense_syst = dense_syst[0] if isinstance(dense_syst, tuple) else dense_syst
    assert np.abs(_kwant_eigs(sparse_syst, k) - _kwant_eigs(dense_syst, k)).max() < 1e-10
