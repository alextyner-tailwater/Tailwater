"""The sparse-native surface path must equal the tbmodels one, exactly.

`SurfaceGreensFunction` and `FermiArcMap` build their Lopez-Sancho layer blocks
straight from a bulk `SparseHR` — partial Fourier sums of H(R) at fixed
perpendicular index — instead of converting to tbmodels, reorienting, building a
`thickness`-cell supercell and densifying it per k-point. These tests pin that
the two routes agree, including for cell-enlarging surface matrices.

Self-contained: the test model is a small synthetic two-band chain-coupled
lattice, so no data files are needed.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
tbmodels = pytest.importorskip("tbmodels")

from tailwater.sparse import SparseHR  # noqa: E402
from tailwater.wannier_wizard import (_reorient_model,  # noqa: E402
                                      _remove_periodicity, _SparseLayerBlocks,
                                      FermiArcMap, SurfaceGreensFunction)


def _toy_sparse(nw=4, seed=0, max_perp=2):
    """A small Hermitian H(R) with hopping out to |R_perp| = max_perp."""
    rng = np.random.default_rng(seed)
    rows, cols, Rs, vals = [], [], [], []
    for rz in range(0, max_perp + 1):
        for rx, ry in ((0, 0), (1, 0), (0, 1)):
            if rz == 0 and (rx, ry) == (0, 0):
                continue                       # R=0 diagonal lives in on_site
            for i in range(nw):
                for j in range(nw):
                    amp = 0.4 / (1 + rx + ry + rz)
                    rows.append(i); cols.append(j); Rs.append((rx, ry, rz))
                    vals.append(amp * (rng.normal() + 1j * rng.normal()))
    return SparseHR(
        num_wann=nw,
        on_site=rng.normal(size=nw),
        rows=np.array(rows), cols=np.array(cols),
        Rs=np.array(Rs, dtype=int), vals=np.array(vals, dtype=complex),
        cell=np.eye(3) * 3.0,
        positions=np.zeros((nw, 3)),
    )


def _tbmodels_blocks(shr, surface, k, thickness=6):
    """What the tbmodels slab route feeds Lopez-Sancho, for comparison."""
    model = _reorient_model(shr.to_tbmodels(uc=shr.cell), surface)
    model.pos = 0 * np.array(model.pos)
    slab = _remove_periodicity(model, direction=2, thickness=thickness)
    n = model.size
    Ham = np.asarray(slab.hamilton(k=np.array(k)))
    return Ham[2 * n:4 * n, 2 * n:4 * n], Ham[2 * n:4 * n, 4 * n:6 * n]


K_POINTS = [[0, 0, 0], [0.3, 0.1, 0], [0.5, 0.5, 0], [0.17, 0.42, 0]]


@pytest.mark.parametrize("surface", [
    np.eye(3, dtype=int),                              # (001), det 1
    np.array([[1, -1, 0], [0, 0, 1], [1, 1, 0]]),      # det 2
    np.array([[1, -1, 0], [0, 1, -1], [1, 1, 1]]),     # det 3
])
def test_sparse_layer_blocks_match_tbmodels_slab(surface):
    """The whole point: identical blocks, including cell-enlarging surfaces."""
    shr = _toy_sparse()
    layers = _SparseLayerBlocks(shr, surface, n_layers=2)
    worst = 0.0
    for k in K_POINTS:
        h00, h01 = layers.blocks(k)
        r00, r01 = _tbmodels_blocks(shr, surface, k)
        assert h00.shape == r00.shape
        worst = max(worst, np.abs(h00 - r00).max(), np.abs(h01 - r01).max())
    assert worst < 1e-10


def test_layer_blocks_are_hermitian_where_they_must_be():
    """H00 is an on-site block, so it is Hermitian at every k."""
    layers = _SparseLayerBlocks(_toy_sparse(), np.eye(3, dtype=int), n_layers=2)
    for k in K_POINTS:
        h00, _ = layers.blocks(k)
        assert np.abs(h00 - h00.conj().T).max() < 1e-12


def test_half_storage_is_expanded_not_double_counted():
    """SparseHR keeps one of each +-R pair; the blocks must match `Hk` exactly.

    Getting this wrong (dropping the conjugate, or adding `on_site` twice) gives
    a non-Hermitian or double-weighted on-site block, which the sum below
    catches immediately.
    """
    shr = _toy_sparse()
    layers = _SparseLayerBlocks(shr, np.eye(3, dtype=int), n_layers=1)
    nw = shr.num_wann
    for k in K_POINTS:
        # h_0 + sum_n (h_n e^{ik_z n} + h_n^dag e^{-ik_z n}) == Hk at that k_z
        kz = 0.23
        full = layers._h_n(0, k).astype(complex)
        for n in range(1, layers.max_perp + 1):
            hn = layers._h_n(n, k)
            full = full + hn * np.exp(2j * np.pi * kz * n) \
                        + hn.conj().T * np.exp(-2j * np.pi * kz * n)
        ref = shr.Hk([k[0], k[1], kz]).toarray()
        assert np.abs(full - ref).max() < 1e-11, "layer sum != SparseHR.Hk"
        assert full.shape == (nw, nw)


def test_surface_greens_function_sparse_equals_dense():
    shr = _toy_sparse()
    kw = dict(surface=np.eye(3, dtype=int), energies=np.linspace(-1, 1, 7),
              k_path=[[0, 0, 0], [0.5, 0, 0]], N_path=5, thickness=6,
              NN=30, eps=0.02, verbose=False)
    sparse = SurfaceGreensFunction(shr, **kw).run()
    dense = SurfaceGreensFunction(shr.to_tbmodels(uc=shr.cell), **kw).run()
    for field in ("spectral_top", "spectral_bottom"):
        a = np.asarray(getattr(sparse, field))
        b = np.asarray(getattr(dense, field))
        assert np.abs(a - b).max() < 1e-9 * max(1.0, np.abs(b).max())


def test_fermi_arc_map_sparse_equals_dense():
    shr = _toy_sparse()
    kw = dict(surface=np.eye(3, dtype=int), energy=0.0, Nx=6, Ny=6,
              thickness=6, NN=30, eps=0.02, verbose=False)
    sparse = FermiArcMap(shr, **kw).run()
    dense = FermiArcMap(shr.to_tbmodels(uc=shr.cell), **kw).run()
    for field in ("spectral_top", "spectral_bottom"):
        a = np.asarray(getattr(sparse, field))
        b = np.asarray(getattr(dense, field))
        assert np.abs(a - b).max() < 1e-9 * max(1.0, np.abs(b).max())


def test_fermi_arc_plot_coords_span_two_dimensions():
    """The surface-BZ projection must not collapse onto a line.

    Taking Cartesian kx/ky did exactly that on an fcc primitive cell — b1 and b2
    have anti-parallel in-plane components there — and `griddata` then failed
    inside Qhull with "initial simplex is flat".
    """
    shr = _toy_sparse()
    shr.cell = np.array([[0.0, 2.7, 2.7], [2.7, 0.0, 2.7], [2.7, 2.7, 0.0]])  # fcc
    res = FermiArcMap(shr, surface=np.eye(3, dtype=int), energy=0.0, Nx=6, Ny=6,
                      thickness=6, NN=30, eps=0.02, verbose=False).run()
    pts = np.column_stack([res.pos_x, res.pos_y])
    sv = np.linalg.svd(pts - pts.mean(axis=0), compute_uv=False)
    assert sv[1] > 1e-6 * sv[0], "plot coordinates are collinear"
