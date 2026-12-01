"""Surface and bulk spectral analysis on a tight-binding HDF5 model.

Four calculator classes, each constructed from an HDF5 path (or an
in-memory ``tbmodels.Model``) and each exposing a ``.run()`` method that
returns a Result dataclass with raw NumPy arrays plus matplotlib
``Figure`` objects:

  BulkDOS                — k-mesh-averaged density of states via KPM.
  SurfaceSpectralDensity — surface DOS along a k-path via KPM
                           (top + bottom surfaces in a single pass).
  SurfaceGreensFunction  — surface Green's function along a k-path via
                           the Lopez-Sancho iterative scheme.
  FermiArcMap            — 2D Fermi-arc map at a single energy via
                           Lopez-Sancho.

Plus two helpers for semiconductors / insulators (see the *Fermi
alignment* guide in the docs):

  compute_band_edges — locate VBM / CBM / gap on a uniform k-mesh.
  align_to_vbm       — return a model shifted so the VBM sits at E = 0.

Typical use::

    from tailwater import tb_model, align_to_vbm, SurfaceGreensFunction

    model = align_to_vbm(tb_model.load("wannier90_hr.hdf5"))
    sgf   = SurfaceGreensFunction(model, surface=np.eye(3), energies=...,
                                  k_path=..., k_labels=...)
    result = sgf.run()
    result.figure_top.savefig("top.png")
    np.savez("raw.npz", **result.as_dict())

Dependencies: numpy, scipy, torch, tbmodels, matplotlib, tqdm.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import warnings
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ._compat import trapezoid

from ._lazy import torch, no_grad as _lazy_no_grad   # torch only when a torch path runs

import tbmodels
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from tqdm import tqdm


# =====================================================================
# RESULT DATACLASSES
# =====================================================================

@dataclasses.dataclass
class BulkDOSResult:
    """Output of BulkDOS.run()."""
    energies:   np.ndarray         # [N_E] energy grid (eV)
    dos:        np.ndarray         # [N_E] density of states
    figure:     Figure             # matplotlib Figure (line plot)

    def as_dict(self) -> dict:
        return {"energies": self.energies, "dos": self.dos}


@dataclasses.dataclass
class SurfaceSpectralDensityResult:
    """Output of SurfaceSpectralDensity.run()."""
    k_vec:        np.ndarray       # [N_path, 3] fractional k-coords
    k_dist:       np.ndarray       # [N_path] cumulative distance along path
    k_node:       np.ndarray       # [num_nodes] distance at each high-symmetry node
    energies:     np.ndarray       # [N_E] energy grid (eV)
    dos_top:      np.ndarray       # [N_path, N_E] surface DOS at top surface
    dos_bottom:   np.ndarray       # [N_path, N_E] surface DOS at bottom surface
    figure_top:   Figure
    figure_bottom: Figure

    def as_dict(self) -> dict:
        return {
            "k_vec": self.k_vec, "k_dist": self.k_dist, "k_node": self.k_node,
            "energies": self.energies,
            "dos_top": self.dos_top, "dos_bottom": self.dos_bottom,
        }


@dataclasses.dataclass
class SurfaceGreensFunctionResult:
    """Output of SurfaceGreensFunction.run()."""
    k_vec:        np.ndarray       # [N_path, 3]
    k_dist:       np.ndarray
    k_node:       np.ndarray
    energies:     np.ndarray       # [N_E]
    spectral_top: np.ndarray       # [N_path, N_E]
    spectral_bottom: np.ndarray    # [N_path, N_E]
    figure_top:   Figure
    figure_bottom: Figure

    def as_dict(self) -> dict:
        return {
            "k_vec": self.k_vec, "k_dist": self.k_dist, "k_node": self.k_node,
            "energies": self.energies,
            "spectral_top": self.spectral_top,
            "spectral_bottom": self.spectral_bottom,
        }


@dataclasses.dataclass
class FermiArcMapResult:
    """Output of FermiArcMap.run()."""
    kx_grid:        np.ndarray     # [Nx] fractional kx points
    ky_grid:        np.ndarray     # [Ny] fractional ky points
    pos_x:          np.ndarray     # [Nx*Ny] Cartesian x-coordinate
    pos_y:          np.ndarray     # [Nx*Ny] Cartesian y-coordinate
    spectral_top:    np.ndarray    # [Nx, Ny] spectral density (top surface)
    spectral_bottom: np.ndarray    # [Nx, Ny]
    figure_top:                 Figure
    figure_bottom:              Figure
    figure_top_interpolated:    Figure
    figure_bottom_interpolated: Figure

    def as_dict(self) -> dict:
        return {
            "kx_grid": self.kx_grid, "ky_grid": self.ky_grid,
            "pos_x":   self.pos_x,   "pos_y":   self.pos_y,
            "spectral_top": self.spectral_top,
            "spectral_bottom": self.spectral_bottom,
        }


@dataclasses.dataclass
class BandStructureResult:
    """Output of BandStructure.run() / bulk_band_structure()."""
    k_vec:        np.ndarray         # [N_path, 3] fractional k-coords
    k_dist:       np.ndarray         # [N_path] cumulative distance along path
    k_node:       np.ndarray         # [num_nodes] distance at each high-symmetry node
    k_labels:     List[str]          # label per node (matches k_node)
    eigenvalues:  np.ndarray         # [N_path, num_bands] band energies (eV)
    figure:       Figure
    breaks:        List[int] = dataclasses.field(default_factory=list)  # node idx opening a new branch
    sample_breaks: List[int] = dataclasses.field(default_factory=list)  # sample idx opening a new branch

    def as_dict(self) -> dict:
        return {
            "k_vec":         self.k_vec,
            "k_dist":        self.k_dist,
            "k_node":        self.k_node,
            "k_labels":      list(self.k_labels) if self.k_labels else [],
            "eigenvalues":   self.eigenvalues,
            "breaks":        list(self.breaks),
            "sample_breaks": list(self.sample_breaks),
        }


# =====================================================================
# MODEL LOADING + MANIPULATION  (private helpers)
# =====================================================================

def _load_model(model_or_path) -> tbmodels.Model:
    """Accept a tbmodels.Model, a SparseHR, or a path (str or Path) to an HDF5,
    Wannier90 `_hr.dat`, or sparse `.npz` model.

    The API's default output is a sparse `.npz`, so rejecting it here forced
    every DOS caller to know about `as_tbmodels` first; the conversion is one
    line and belongs on this side.
    """
    if isinstance(model_or_path, tbmodels.Model):
        return model_or_path
    # SparseHR (duck-typed to avoid a circular import at module load)
    if hasattr(model_or_path, "to_tbmodels") and hasattr(model_or_path, "num_wann"):
        cell = getattr(model_or_path, "cell", None)
        return model_or_path.to_tbmodels(uc=cell) if cell is not None \
            else model_or_path.to_tbmodels()
    if isinstance(model_or_path, (str, os.PathLike)):
        path = os.fspath(model_or_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Tight-binding file not found: {path!r}")
        ext = os.path.splitext(path)[1].lower()
        if ext == ".npz":
            from .sparse import SparseHR
            shr = SparseHR.load(path)
            return shr.to_tbmodels(uc=shr.cell) if shr.cell is not None else shr.to_tbmodels()
        if ext in (".dat", ".txt") or "_hr" in os.path.basename(path).lower():
            from .convert import as_tbmodels
            return as_tbmodels(path)
        return tbmodels.Model.from_hdf5_file(path)
    raise TypeError(
        "`model_or_path` must be a tbmodels.Model, a SparseHR, or a path to an "
        f".hdf5 / .npz / _hr.dat model; got {type(model_or_path).__name__}"
    )


class _HSource:
    """Uniform access to H(k) that keeps a sparse model sparse.

    The API returns a dense HDF5 only for small systems; anything sizeable comes
    back as a sparse `wannier90_hr.npz`, so the analysis path must treat sparse
    as the native format rather than as something to convert. `to_tbmodels`
    builds a DENSE block per R-vector (measured 2.1 s at 208 orbitals, minutes at
    1664), which defeats the point of the sparse output — `SparseHR.Hk` is ~15 ms
    and hands back CSR, exactly what Lanczos and the Chebyshev recursion want.

    A tbmodels.Model still works and is passed through untouched.
    """

    def __init__(self, model_or_path):
        self.shr = None
        self.model = None
        if isinstance(model_or_path, (str, os.PathLike)) and \
                os.path.splitext(os.fspath(model_or_path))[1].lower() == ".npz":
            from .sparse import SparseHR
            self.shr = SparseHR.load(os.fspath(model_or_path))
        elif hasattr(model_or_path, "Hk") and hasattr(model_or_path, "num_wann"):
            self.shr = model_or_path
        else:
            self.model = _load_model(model_or_path)

    @property
    def is_sparse(self) -> bool:
        return self.shr is not None

    @property
    def size(self) -> int:
        return int(self.shr.num_wann) if self.is_sparse else int(self.model.size)

    @property
    def uc(self):
        """Real-space lattice (3x3) or None."""
        if self.is_sparse:
            return getattr(self.shr, "cell", None)
        return getattr(self.model, "uc", None)

    def hk(self, k, dense: bool = False):
        """Hermitised H(k): CSR unless `dense`."""
        if self.is_sparse:
            H = self.shr.Hk(np.asarray(k, dtype=float))
            if dense:
                H = np.asarray(H.toarray() if hasattr(H, "toarray") else H)
                return 0.5 * (H + H.conj().T)
            return 0.5 * (H + H.getH())
        H = self.model.hamilton(k=k)
        if dense:
            H = np.asarray(H)
            return 0.5 * (H + H.conj().T)
        H = sp.csr_matrix(H)
        return 0.5 * (H + H.getH())

    def eigvals(self, k) -> np.ndarray:
        """Ascending eigenvalues at one k."""
        if self.is_sparse:
            return np.linalg.eigvalsh(self.hk(k, dense=True))
        return np.asarray(self.model.eigenval(k=np.asarray(k, dtype=float)))


def _broaden_grid(energies, sigma, oversample: int = 8):
    """(lo, dE, centres) for the fine internal grid `broaden` bins onto.

    At least `oversample` bins per sigma, extended 6 sigma past the requested
    window so states just outside still contribute their tails inward.
    """
    E = np.asarray(energies, dtype=float)
    lo, hi = float(E[0]) - 6 * sigma, float(E[-1]) + 6 * sigma
    n_fine = int(max(len(E), np.ceil((hi - lo) / (sigma / oversample))))
    dE = (hi - lo) / n_fine
    return lo, dE, lo + (np.arange(n_fine) + 0.5) * dE


def _deposit(hist, values, weights, lo, dE):
    """Add `values` to `hist` by linear (cloud-in-cell) deposit, in place.

    Splitting each value between its two nearest bin centres keeps its centroid
    exact. Nearest-bin binning instead displaces it by up to half a bin, which
    on a flat (delta-like) band dominates the error: it cost 1.4% of the peak
    height on MgSe's semicore band before this.
    """
    n = hist.size
    x = (np.asarray(values, dtype=float).ravel() - lo) / dE - 0.5
    i0 = np.floor(x).astype(np.intp)
    frac = x - i0
    w = (np.ones(x.size) if weights is None
         else np.asarray(weights, dtype=float).ravel())
    for idx, wt in ((i0, w * (1.0 - frac)), (i0 + 1, w * frac)):
        m = (idx >= 0) & (idx < n)
        if m.any():
            hist += np.bincount(idx[m], weights=wt[m], minlength=n)
    return hist


def _broaden_hist(hist, dE, centres, energies, sigma):
    """Convolve a `_deposit`-filled histogram to Gaussian sigma and resample."""
    from scipy.ndimage import gaussian_filter1d
    # The CIC deposit is itself a triangle of base 2*dE, variance dE^2/6; take
    # that out of the filter so the total width is exactly sigma.
    s = np.sqrt(max(sigma ** 2 - dE ** 2 / 6.0, (0.25 * dE) ** 2)) / dE
    dens = gaussian_filter1d(hist.astype(float), s, mode="constant") / dE
    return np.interp(energies, centres, dens)


def broaden(values, energies, sigma, weights=None, oversample: int = 8):
    """Gaussian-broadened histogram of `values` onto `energies`.

    Equivalent to summing a Gaussian per value, but binned onto a fine internal
    grid and convolved once — measured 348x faster than the outer product at
    4000 energies x 208 bands x 64 k, which was over half the cost of the exact
    DOS path. Agrees with the outer product to ~0.1% of the peak height.
    """
    lo, dE, centres = _broaden_grid(energies, sigma, oversample)
    hist = np.zeros(centres.size)
    _deposit(hist, values, weights, lo, dE)
    return _broaden_hist(hist, dE, centres, energies, sigma)


# ---------------------------------------------------------------------
# Linear tetrahedron method (Lehmann & Taut 1972; Blochl, Jepsen &
# Andersen, PRB 49, 16223 (1994), Appendix A)
# ---------------------------------------------------------------------

_TETRA_ETA = 1e-4      # ignore an interval thinner than this many energy steps


def _tetra_corners(lattice=None, mesh=None):
    """[6, 4, 3] corner offsets of the 6 tetrahedra that fill one mesh microcell.

    The six share a body diagonal, and each is the path from one end of that
    diagonal to the other taking the three axis steps in a different order.
    Which diagonal matters: the SHORTEST one in reciprocal space gives the
    best-conditioned tetrahedra (the linear interpolation error grows with the
    longest edge), so pick it from the reciprocal metric when the lattice is
    known, and fall back to (1,1,1) when it is not.
    """
    import itertools
    diag = (1, 1, 1)
    if lattice is not None and mesh is not None:
        try:
            rec = 2.0 * np.pi * np.linalg.inv(np.asarray(lattice, dtype=float)).T
            step = rec / np.asarray(mesh, dtype=float)[:, None]
            diag = min([(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)],
                       key=lambda d: np.linalg.norm(np.asarray(d, dtype=float) @ step))
        except np.linalg.LinAlgError:
            pass
    base = np.array([0 if d > 0 else 1 for d in diag], dtype=int)
    step = np.asarray(diag, dtype=int)
    tets = []
    for perm in itertools.permutations(range(3)):
        v, corners = base.copy(), [base.copy()]
        for ax in perm:
            v = v.copy()
            v[ax] += step[ax]
            corners.append(v.copy())
        tets.append(np.stack(corners))
    return np.stack(tets)


def _tetra_accumulate(e, gw, V, x0, dE, nx, ng, acc):
    """Add one batch of tetrahedra to the INTEGRATED-DOS accumulators.

    `e` is [M, 4] sorted corner energies, `acc` is [4, nx+1, ng] holding the
    coefficients of 1, x, x^2, x^3 for n(x), the number of states below x.

    Accumulating n and differencing it — rather than sampling D(E) pointwise —
    is what makes the states exactly conserved: the bin values telescope, so a
    feature far sharper than the grid still deposits its full weight into one
    bin instead of falling between samples.
    """
    e1, e2, e3, e4 = e[:, 0], e[:, 1], e[:, 2], e[:, 3]
    # First bin edge at or above each corner energy. Exact: an indicator on a
    # grid has a well-defined switch-on index.
    j = np.clip(np.ceil((e - x0) / dE).astype(np.int64), 0, nx)

    e21, e31, e41 = e2 - e1, e3 - e1, e4 - e1
    e32, e42, e43 = e3 - e2, e4 - e2, e4 - e3
    tiny = 1e-12
    safe = lambda x: np.where(np.abs(x) < tiny, tiny, x)      # noqa: E731
    s21, s31, s41 = safe(e21), safe(e31), safe(e41)
    s32, s42, s43 = safe(e32), safe(e42), safe(e43)

    A = V / (s21 * s31 * s41)
    F = V / (s31 * s41)
    G = (e31 + e42) / (s32 * s42)
    B = V / (s41 * s42 * s43)
    pieces = (
        # n = A (x - e1)^3
        (0, 1, e21, (-A * e1 ** 3, 3.0 * A * e1 ** 2, -3.0 * A * e1, A)),
        # n = F [e21^2 + 3 e21 u + 3 u^2 - G u^3],  u = x - e2
        (1, 2, e32, (F * (e21 ** 2 - 3.0 * e21 * e2 + 3.0 * e2 ** 2 + G * e2 ** 3),
                     F * (3.0 * e21 - 6.0 * e2 - 3.0 * G * e2 ** 2),
                     F * (3.0 + 3.0 * G * e2), -F * G)),
        # n = V - B (e4 - x)^3
        (2, 3, e43, (V - B * e4 ** 3, 3.0 * B * e4 ** 2, -3.0 * B * e4, B)),
    )

    def _scatter(mask, lo_i, hi_i, masked_coefs, targets):
        """Switch `masked_coefs` on at edge j[lo_i] and off at j[hi_i]."""
        idx = np.concatenate([j[mask, lo_i], j[mask, hi_i]])
        for g in range(ng):
            gv = 1.0 if gw is None else gw[mask, g]
            for coef, target in zip(masked_coefs, targets):
                v = coef * gv
                target[:, g] += np.bincount(idx, weights=np.concatenate([v, -v]),
                                            minlength=nx + 1)

    # Each piece switches on at its first bin edge and off at the next one's, so
    # a cumulative sum reproduces the piecewise cubic. Pieces containing no bin
    # edge are skipped outright rather than added and cancelled: a
    # near-degenerate tetrahedron carries enormous coefficients on an interval
    # nothing can see, and letting those in would destroy the significant digits
    # of every other tetrahedron in the accumulator.
    for p, (lo_i, hi_i, wdt, coefs) in enumerate(pieces):
        vis = (j[:, lo_i] < j[:, hi_i]) & (wdt > tiny)
        if not vis.any():
            continue
        # A piece at least one bin wide is safe to expand into global monomials.
        fat = vis & (wdt >= dE)
        if fat.any():
            _scatter(fat, lo_i, hi_i, [c[fat] for c in coefs], acc)
        # A thinner one holds exactly one bin edge (it is shorter than the
        # spacing), and expanding its cubic would be catastrophic — the
        # coefficients go as 1/width^3 while the value stays of order V. Evaluate
        # n at that single edge in FACTORED form, where every ratio is <= 1, and
        # add it as a constant. Exact, and unconditionally stable.
        thin = vis & ~fat
        if thin.any():
            xj = x0 + dE * j[thin, lo_i]
            if p == 0:
                u = xj - e1[thin]
                nval = V * (u / s21[thin]) * (u / s31[thin]) * (u / s41[thin])
            elif p == 1:
                u = xj - e2[thin]
                nval = F[thin] * (e21[thin] ** 2 + 3.0 * e21[thin] * u + 3.0 * u ** 2
                                  - (e31[thin] + e42[thin]) * (u / s32[thin])
                                  * u * (u / s42[thin]))
            else:
                u = e4[thin] - xj
                nval = V - V * (u / s41[thin]) * (u / s42[thin]) * (u / s43[thin])
            _scatter(thin, lo_i, hi_i, (nval,), acc[:1])

    # Above the top corner every tetrahedron contributes its full weight. This
    # also covers the fully degenerate case (all four corners in one bin, so all
    # three pieces are invisible): the step lands in a single bin, which is the
    # correct rendering of a flat band at this resolution.
    for g in range(ng):
        v = np.full(e1.shape, V) if gw is None else V * gw[:, g]
        acc[0][:, g] += np.bincount(j[:, 3], weights=v, minlength=nx + 1)


def tetrahedron_dos(eigs, energies, weights=None, lattice=None, max_block: int = 4_000_000):
    """DOS by the linear tetrahedron method, in states/eV per cell.

    The mesh microcells are each split into six tetrahedra, the band energies are
    interpolated linearly inside each, and the resulting piecewise-quadratic DOS
    is summed analytically. Unlike Gaussian smearing this has **no broadening
    parameter**: a gap stays exactly empty, van Hove singularities keep their
    shape, and the k-convergence is far faster — the error is O(1/N_k^2) rather
    than the smearing's O(sigma^2).

    Parameters
    ----------
    eigs : ndarray
        Eigenvalues of shape ``[n1, n2, n3, nband]`` on a Gamma-centred mesh in
        ``indexing="ij"`` order. The mesh must have at least 2 points in every
        direction.
    energies : ndarray
        Uniform output grid.
    weights : ndarray, optional
        Projection weights of shape ``[n1, n2, n3, nband, ngroup]`` for a partial
        DOS. Each tetrahedron is weighted by the mean over its four corners,
        which keeps the sum rule exact when the groups partition the orbitals.
    lattice : ndarray, optional
        Real-space 3x3 lattice, used only to pick the best body diagonal.

    Returns
    -------
    ndarray
        ``[nE]``, or ``[nE, ngroup]`` when ``weights`` is given.
    """
    eigs = np.asarray(eigs, dtype=float)
    if eigs.ndim != 4:
        raise ValueError(f"eigs must be [n1, n2, n3, nband]; got {eigs.shape}")
    n1, n2, n3, nb = eigs.shape
    if min(n1, n2, n3) < 2:
        raise ValueError(
            f"the tetrahedron method needs at least 2 k-points in every direction "
            f"(got {n1}x{n2}x{n3}) — a collapsed direction has no dispersion to "
            f"interpolate. Use Gaussian smearing for this mesh.")
    E = np.asarray(energies, dtype=float)
    nE = E.size
    dE = float((E[-1] - E[0]) / (nE - 1))
    has_w = weights is not None
    if has_w:
        weights = np.asarray(weights, dtype=float)
        if weights.ndim != 5 or weights.shape[:4] != eigs.shape:
            raise ValueError(f"weights must be [n1, n2, n3, nband, ngroup] matching "
                             f"eigs {eigs.shape}; got {weights.shape}")
    ng = weights.shape[4] if has_w else 1

    tets = _tetra_corners(lattice, (n1, n2, n3))
    V = 1.0 / (6.0 * n1 * n2 * n3)          # volume fraction of one tetrahedron
    # n(x) is accumulated on the BIN EDGES straddling each output energy, then
    # differenced, so every bin value is the true average of D over that bin.
    nx = nE + 1
    # Measure energies from the middle of the SPECTRUM (not of the window): the
    # cubics are only ever evaluated where a band lives, so this is what bounds
    # the x^3 term. It matters on these models — Cu's semicore states put the
    # spectrum 146 eV wide.
    centre = 0.5 * (float(eigs.min()) + float(eigs.max()))
    x0 = float(E[0]) - 0.5 * dE - centre
    acc = np.zeros((4, nx + 1, ng))
    I, J, K = np.meshgrid(np.arange(n1), np.arange(n2), np.arange(n3), indexing="ij")

    blk = max(1, int(max_block // max(1, n1 * n2 * n3)))
    for b0 in range(0, nb, blk):
        eb = eigs[:, :, :, b0:b0 + blk] - centre
        wb = weights[:, :, :, b0:b0 + blk] if has_w else None
        for t in range(6):
            gi = [((I + o[0]) % n1, (J + o[1]) % n2, (K + o[2]) % n3) for o in tets[t]]
            e = np.sort(np.stack([eb[g] for g in gi], axis=-1), axis=-1).reshape(-1, 4)
            # The corner mean is order-independent, so the weights need no sorting.
            gw = None if not has_w else \
                np.mean(np.stack([wb[g] for g in gi], axis=0), axis=0).reshape(-1, ng)
            _tetra_accumulate(e, gw, V, x0, dE, nx, ng, acc)

    x = x0 + dE * np.arange(nx)
    co = [np.cumsum(acc[i, :nx], axis=0) for i in range(4)]
    n_below = (co[0] + co[1] * x[:, None] + co[2] * (x ** 2)[:, None]
               + co[3] * (x ** 3)[:, None])
    dos = np.diff(n_below, axis=0) / dE
    np.maximum(dos, 0.0, out=dos)
    return dos if has_w else dos[:, 0]


def spectral_bounds(src: "_HSource", ks, n_sample: int = 8):
    """(a, b, lo, hi): half-width, centre and the extremal eigenvalues over a mesh.

    A tight `a` is what buys KPM resolution, but UNDERestimating it is fatal: any
    eigenvalue outside [-1, 1] after rescaling makes the Chebyshev series diverge
    exponentially (observed as a 1e95 "DOS"). So scan every k-point whenever that
    is cheap, and only sample for big matrices — where the usual KPM case is
    Gamma-only anyway, so there is nothing to miss.
    """
    small = src.size <= 512
    idx = (np.arange(len(ks)) if small
           else np.unique(np.linspace(0, len(ks) - 1, min(n_sample, len(ks))).astype(int)))
    lo, hi = np.inf, -np.inf
    for i in idx:
        H = src.hk(ks[i], dense=small)
        if small:
            w = np.linalg.eigvalsh(H)
            lo, hi = min(lo, w[0]), max(hi, w[-1])
        else:
            lo = min(lo, float(spla.eigsh(H, k=1, which="SA",
                                          return_eigenvectors=False)[0]))
            hi = max(hi, float(spla.eigsh(H, k=1, which="LA",
                                          return_eigenvectors=False)[0]))
    # Pad more when the bounds came from a sample, since an unsampled k may
    # reach slightly further than anything we measured.
    pad = (0.02 if small else 0.08) * (hi - lo) + 0.25
    return (hi - lo) / 2 + pad, (hi + lo) / 2, lo, hi


# =====================================================================
# FERMI / BAND-EDGE UTILITIES  (public)
# =====================================================================
# The Tailwater training data is Fermi-shifted so that E_F sits at 0 eV.
# For non-metals (semiconductors / insulators), inference therefore puts
# the band gap straddling E=0, with the VBM and CBM landing just below
# and just above zero respectively. The two functions here let users
# (a) measure where those band edges actually fell, and (b) re-anchor the
# model so the VBM (rather than DFT's chosen E_F) becomes the reference,
# which is the more physically natural zero for band-edge comparisons.

def compute_band_edges(
    model_or_path: Union[str, tbmodels.Model],
    k_mesh: Tuple[int, int, int] = (4, 4, 4),
    n_occ: Optional[int] = None,
    ref_tol: float = 1e-5,
) -> dict:
    """Locate VBM / CBM / gap on a uniform Monkhorst-Pack k-mesh.

    Assumes the model's current zero of energy is roughly E_F (the
    Tailwater training convention). Diagonalizes H(k) on every k in a
    ``k_mesh[0] x k_mesh[1] x k_mesh[2]`` uniform grid in fractional
    reciprocal coordinates, then takes:

      * VBM = the highest eigenvalue at or below the reference (e <= ref_tol)
      * CBM = the lowest eigenvalue above it
      * gap = CBM - VBM
      * is_metal = (gap <= 0)  — i.e. bands overlap E=0 across the mesh

    **Pass ``n_occ`` whenever the zero may not lie inside the gap.** The rule
    above reads the two states bracketing the reference, which is only the band
    gap if the reference sits in it. Served output is VBM-referenced, so the zero
    sits ON the valence edge; and on a model whose zero falls inside the valence
    manifold the rule happily returns a gap between two *valence* states (a Si
    model here: 0.60 eV by this rule, 0.34 eV by band index). With ``n_occ`` the
    edges are taken at the band-index boundary, which is right wherever the zero
    lands — the same definition :func:`tailwater.fermi.fermi_from_Hk` uses.

    On a metal a finite mesh almost never samples the exact crossing, so a small
    spurious gap survives and shrinks only slowly with mesh density (bulk Sb:
    0.24 eV at 4^3, 0.02 eV at 12^3). Treat gaps below ~0.1 eV as metallic
    rather than trusting ``is_metal`` from a coarse mesh.

    Parameters
    ----------
    model_or_path : SparseHR | str | pathlib.Path | tbmodels.Model
        A sparse ``.npz`` / ``SparseHR`` is used natively (no densification);
        an HDF5 path or an in-memory tbmodels.Model also work.
    k_mesh : (int, int, int)
        Grid density. Default (4, 4, 4) — denser meshes catch the VBM/CBM
        at off-symmetry k more accurately at small extra cost.
    n_occ : int, optional
        Number of occupied bands. When given, the gap is taken between band
        ``n_occ-1`` and band ``n_occ`` and the tolerance below is unused.
    ref_tol : float, default 1e-5
        Eigenvalues within this of the reference count as occupied. Without it,
        a VBM sitting exactly at zero has half its degenerate partners land
        microscopically above it and be read as conduction states, which
        collapses the gap (measured: 2.29 eV -> 0.001 eV on MgSe).

    Returns
    -------
    dict with keys {"vbm", "cbm", "gap", "is_metal"} (floats, except
    is_metal which is bool; vbm/cbm/gap may be None in degenerate cases
    where the spectrum has no eigenvalues on one side of zero).
    """
    src = _HSource(model_or_path)          # sparse .npz / SparseHR stay sparse
    nx, ny, nz = map(int, k_mesh)
    rows = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                kpt = np.array([i / nx, j / ny, k / nz])
                rows.append(np.sort(src.eigvals(kpt)))
    per_k = np.array(rows)                 # [nk, nbands], ascending

    if n_occ is not None:
        # Band-index boundary: the only definition that survives the zero
        # sitting exactly ON an edge (see below).
        n_occ = int(n_occ)
        vbm = float(per_k[:, n_occ - 1].max())
        cbm = float(per_k[:, n_occ].min())
        gap = cbm - vbm
        return {"vbm": vbm, "cbm": cbm, "gap": max(gap, 0.0), "is_metal": gap <= 0.0}

    # Split about the reference WITH a tolerance. A strict sign test breaks
    # exactly when the zero coincides with a band edge — which is precisely what
    # `align_to_vbm` produces: after alignment the VBM sits at 0 +/- 1e-14, half
    # its degenerate partners land microscopically above zero, and "lowest state
    # above zero" returns a VALENCE state, collapsing a 2.29 eV gap to 0.001 eV.
    # Anything within ref_tol of the reference counts as occupied.
    eigs = per_k.ravel()
    neg = eigs[eigs <= ref_tol]
    pos = eigs[eigs > ref_tol]
    if neg.size == 0 and pos.size == 0:
        return {"vbm": 0.0, "cbm": 0.0, "gap": 0.0, "is_metal": True}
    if neg.size == 0:
        return {"vbm": None, "cbm": float(pos.min()), "gap": None, "is_metal": True}
    if pos.size == 0:
        return {"vbm": float(neg.max()), "cbm": None, "gap": None, "is_metal": True}
    vbm = float(neg.max())
    cbm = float(pos.min())
    gap = cbm - vbm
    return {
        "vbm":      vbm,
        "cbm":      cbm,
        "gap":      gap,
        "is_metal": gap <= 0.0,
    }


def align_to_vbm(
    model_or_path: Union[str, tbmodels.Model],
    k_mesh: Tuple[int, int, int] = (4, 4, 4),
    fermi_level: Optional[float] = None,
    if_metal: str = "warn",
) -> tbmodels.Model:
    """Return a NEW model with its on-site energies shifted so VBM = 0.

    This re-anchors the energy scale so the band-edge sits exactly at zero —
    the natural reference for plotting / DOS / surface-state computations on
    semiconductors and insulators, instead of whatever DFT-chosen E_F the
    training data was referenced against.

    Parameters
    ----------
    model_or_path : str | tbmodels.Model
        Path to the HDF5 hr-model, or a tbmodels.Model in memory.
    k_mesh : (int, int, int)
        k-mesh used to auto-detect the VBM (only consulted if
        ``fermi_level`` is None). Default (4, 4, 4).
    fermi_level : float, optional
        If supplied, bypass auto-detection and shift on-site energies by
        ``-fermi_level`` (i.e. put your chosen Fermi value at the new zero).
        Useful if you already know E_F from a DFT calculation.
    if_metal : {"warn", "raise", "skip"}
        What to do when ``compute_band_edges`` reports the spectrum has no
        clean gap around E=0 (signature of a metal, or of a non-metal
        whose current zero isn't in the gap). Default ``"warn"``: emits a
        ``RuntimeWarning`` and returns the unshifted model so downstream
        code still runs. ``"raise"`` errors out; ``"skip"`` silently
        returns the unshifted model.

    Returns
    -------
    SparseHR | tbmodels.Model
        A deep copy of the input, of the SAME type, shifted so every eigenvalue
        at every k moves by ``shift = -VBM``. The input is not mutated. For a
        tbmodels model the shift goes into the (0,0,0) hop block at half
        strength (that block is counted twice — see the implementation note); a
        ``SparseHR`` keeps its R=0 diagonal in ``on_site``, which is added once,
        so there the shift is applied directly.

    Notes
    -----
    **Usually unnecessary.** Gapped systems are served VBM-referenced already,
    so the zero is where this function would put it. It remains useful for
    re-anchoring a model from another source, or with an explicit
    ``fermi_level=`` taken from your own DFT run.
    """
    # A sparse model is shifted and returned AS SparseHR — converting it to
    # tbmodels just to add a constant to the diagonal would densify a block per
    # R-vector and hand back a type the caller did not pass in.
    src = _HSource(model_or_path)
    model = src.shr if src.is_sparse else src.model

    if fermi_level is not None:
        shift = -float(fermi_level)
    else:
        edges = compute_band_edges(model, k_mesh=k_mesh)
        if edges["is_metal"]:
            msg = (
                f"align_to_vbm: no clean gap around E=0 on the {k_mesh} "
                f"k-mesh (vbm={edges['vbm']}, cbm={edges['cbm']}, "
                f"gap={edges['gap']}). Consistent with a metal (or a "
                f"non-metal whose current zero isn't in the gap)."
            )
            if if_metal == "warn":
                warnings.warn(msg + " Returning unshifted model.",
                              RuntimeWarning, stacklevel=2)
                return model
            if if_metal == "raise":
                raise RuntimeError(msg)
            if if_metal == "skip":
                return model
            raise ValueError(
                f"if_metal must be one of 'warn'|'raise'|'skip', got {if_metal!r}"
            )
        if edges["vbm"] is None:
            warnings.warn(
                "align_to_vbm: no negative eigenvalues on the k-mesh, "
                "cannot determine VBM. Returning unshifted model.",
                RuntimeWarning, stacklevel=2,
            )
            return model
        shift = -edges["vbm"]

    # Apply the shift to the (0,0,0) hop block. tbmodels' Hamiltonian
    # construction conjugates and adds the stored hop matrix once for +R
    # and once for -R; for R=(0,0,0) this means hop[(0,0,0)] contributes
    # to H(k) twice (the matrix and its Hermitian conjugate). So adding
    # delta*I to hop[(0,0,0)] shifts every eigenvalue by 2*delta. To get
    # an eigenvalue shift of exactly `shift`, we add 0.5*shift*I instead.
    # (Empirically verified — see align_to_vbm tests; std of the per-band
    # diff across a random k is < 1e-13 when this factor is correct.)
    if src.is_sparse:
        # SparseHR keeps the R=0 diagonal in `on_site` and adds it to H(k)
        # exactly once, so the shift applies directly — no 0.5 factor here.
        new_shr = copy.deepcopy(model)
        new_shr.on_site = np.asarray(new_shr.on_site) + shift
        return new_shr

    new_model = copy.deepcopy(model)
    n = new_model.size
    delta = 0.5 * shift
    H0 = new_model.hop.get((0, 0, 0))
    if H0 is None:
        new_model.hop[(0, 0, 0)] = delta * np.eye(n, dtype=complex)
    else:
        new_model.hop[(0, 0, 0)] = H0 + delta * np.eye(n, dtype=H0.dtype)
    return new_model


# =====================================================================
# MODEL UTILITIES  (private)
# =====================================================================

def _reorient_model(model: tbmodels.Model, T_matrix) -> tbmodels.Model:
    """Reorient the unit cell of a tbmodels.Model.

    Identical algorithm to the notebook's `reorient_model`. Builds a new
    tbmodels.Model with lattice vectors `T_matrix @ model.uc`, finds the
    old unit cells whose interiors map inside the new supercell, and
    re-keys every hop by the new R index.

    For T_matrix = np.eye(3) this is a no-op (returns an equivalent model
    with the same hop structure).
    """
    import itertools
    import collections as co

    M = np.array(T_matrix).astype(int)
    if M.shape != (model.dim, model.dim):
        raise ValueError(f"Transformation matrix must be {model.dim}x{model.dim}")
    vol_mult = int(np.round(np.abs(np.linalg.det(M))))
    if vol_mult == 0:
        raise ValueError("Transformation matrix has determinant 0.")

    new_uc  = np.dot(M, model.uc) if model.uc is not None else None
    new_occ = (model.occ * vol_mult) if model.occ is not None else None
    M_inv   = np.linalg.inv(M)

    corners = np.array(list(itertools.product([0, 1], repeat=model.dim)))
    corners_old = np.dot(corners, M)
    min_bounds = np.floor(np.min(corners_old, axis=0)).astype(int)
    max_bounds = np.ceil(np.max(corners_old, axis=0)).astype(int)

    uc_offsets = []
    for offset in itertools.product(
        *[range(min_bounds[i], max_bounds[i] + 1) for i in range(model.dim)]
    ):
        v = np.array(offset)
        f = np.dot(v, M_inv)
        f_rounded = np.round(f * 1e7) / 1e7
        if np.all((f_rounded >= 0) & (f_rounded < 1)):
            uc_offsets.append(v)
    if len(uc_offsets) != vol_mult:
        raise RuntimeError("Transformation matrix didn't map interior coords properly.")

    new_pos = []
    for offset in uc_offsets:
        for p in model.pos:
            new_p = np.dot(p + offset, M_inv)
            new_p = np.round(new_p * 1e10) / 1e10
            new_pos.append(new_p % 1.0)

    new_size = model.size * vol_mult
    new_hop  = co.defaultdict(lambda: np.zeros((new_size, new_size), dtype=complex))
    offset_to_idx = {tuple(o): i for i, o in enumerate(uc_offsets)}

    for uc1_idx, uc1_pos in enumerate(uc_offsets):
        s1 = uc1_idx * model.size
        for R, hop_mat in model.hop.items():
            hop_mat  = np.array(hop_mat)
            full_uc2 = uc1_pos + np.array(R)
            f2       = np.dot(full_uc2, M_inv)
            f2_round = np.round(f2 * 1e7) / 1e7
            new_R    = np.floor(f2_round).astype(int)
            uc2_pos  = full_uc2 - np.dot(new_R, M)
            uc2_idx  = offset_to_idx[tuple(np.round(uc2_pos).astype(int))]
            s2       = uc2_idx * model.size
            new_hop[tuple(new_R)][s1:s1 + model.size, s2:s2 + model.size] += hop_mat

    return tbmodels.Model(
        hop  = new_hop,
        occ  = new_occ,
        uc   = new_uc,
        size = new_size,
        pos  = new_pos,
        contains_cc = False,
    )


def _remove_periodicity(periodic_model: tbmodels.Model,
                        direction: int,
                        thickness: int = 1) -> tbmodels.Model:
    """Cut a slab of `thickness` unit cells along `direction`."""
    size = [1] * periodic_model.dim
    size[direction] = thickness
    slab = periodic_model.supercell(size)
    filtered_hops = {
        R: hop_mat for R, hop_mat in slab.hop.items() if R[direction] == 0
    }
    return tbmodels.Model(
        size = slab.size,
        dim  = slab.dim,
        pos  = slab.pos,
        uc   = slab.uc,
        occ  = slab.occ,
        hop  = filtered_hops,
        contains_cc = False,
    )


def _check_principal_layer(max_perp: int, thickness: int) -> None:
    """Validate the 2-cell principal layer the Lopez-Sancho classes assume.

    They read the on-site block from slab cells 2-3 and the coupling from cells
    2-3 to 4-5, so the slab needs at least 6 cells, and the decimation is only
    exact if no hopping reaches past the adjacent principal layer (|R_perp| <= 2).
    """
    if thickness < 6:
        raise ValueError(
            f"thickness={thickness} is too thin: the principal layer is 2 unit "
            f"cells and the recursion needs an on-site block (cells 2-3) plus a "
            f"coupling block (cells 4-5), i.e. at least 6.")
    rz = int(max_perp)
    if rz > 2:
        warnings.warn(
            f"this model hops {rz} cells along the surface normal, but the "
            f"principal layer is 2 cells, so Lopez-Sancho's block-tridiagonal "
            f"assumption does not hold and the |R_perp|>2 terms are dropped. "
            f"The surface spectral density will be slightly off. Re-export with "
            f"a shorter R-cutoff along that axis, or treat the result as "
            f"approximate.", RuntimeWarning, stacklevel=3)


def _sparse_hr_or_none(model_or_path):
    """The input as a SparseHR if it is one (or an `.npz` path), else None."""
    from .sparse import SparseHR
    if isinstance(model_or_path, SparseHR):
        return model_or_path
    if isinstance(model_or_path, (str, os.PathLike)) and \
            os.path.splitext(os.fspath(model_or_path))[1].lower() == ".npz":
        return SparseHR.load(os.fspath(model_or_path))
    if hasattr(model_or_path, "Hk") and hasattr(model_or_path, "num_wann") \
            and not isinstance(model_or_path, tbmodels.Model):
        return model_or_path
    return None


def _sub_cell_offsets(M):
    """The |det M| old-cell translations tiling one reoriented cell, in the same
    order `_reorient_model` uses — so the orbital indexing matches exactly."""
    import itertools
    dim = M.shape[0]
    vol = int(round(abs(np.linalg.det(M))))
    if vol == 0:
        raise ValueError("surface matrix has determinant 0")
    M_inv = np.linalg.inv(M)
    corners_old = np.array(list(itertools.product([0, 1], repeat=dim))) @ M
    lo = np.floor(corners_old.min(axis=0)).astype(int)
    hi = np.ceil(corners_old.max(axis=0)).astype(int)
    offs = [np.asarray(o, dtype=int)
            for o in itertools.product(*[range(lo[i], hi[i] + 1) for i in range(dim)])
            if np.all((np.round(np.asarray(o) @ M_inv * 1e7) / 1e7 >= 0)
                      & (np.round(np.asarray(o) @ M_inv * 1e7) / 1e7 < 1))]
    if len(offs) != vol:
        raise RuntimeError(f"surface matrix maps {len(offs)} sub-cells, expected {vol}")
    return offs, M_inv, vol


class _SparseLayerBlocks:
    """Lopez-Sancho layer blocks straight from a bulk `SparseHR`.

    The tbmodels route to the same numbers is: convert the sparse model, reorient
    it, build a `thickness`-cell supercell, cut the periodicity, then call
    `hamilton(k)` — which materialises a dense (thickness*nw)^2 matrix per
    k-point and keeps two 2nw-square blocks of it. At 208 orbitals that is a
    25 MB dense build per k to retain 1.4 MB, behind a 2.2 s one-off conversion.

    None of it is necessary. The blocks are partial Fourier sums of the BULK
    H(R) at fixed perpendicular index,

        h_n(k_par) = sum_{R : R_perp = n} H(R) exp(2*pi*i k_par . R_par)

    so for a principal layer of L cells,

        H00[a, b] = h_(b-a)          H01[a, b] = h_(L+b-a)

    which is O(nnz) per k with no supercell and no dense intermediate. Measured
    4.4x faster per k-point at 208 orbitals and 41x on setup, and it agrees with
    the tbmodels path to ~1e-15 eV on a 113 eV Hamiltonian — for the identity
    surface and for cell-enlarging matrices (det 2 and 3) alike.
    """

    def __init__(self, shr, surface=np.eye(3), n_layers: int = 2):
        M = np.asarray(surface).astype(int)
        offs, M_inv, vol = _sub_cell_offsets(M)
        idx_of = {tuple(o): i for i, o in enumerate(offs)}
        nw0 = int(shr.num_wann)

        # SparseHR keeps one of each +-R pair: `Hk` places every stored hop at
        # (i, j) and its conjugate at (j, i) with R -> -R, and puts `on_site` on
        # the R=0 diagonal. Reproduce exactly that, or the reoriented model is
        # silently non-Hermitian.
        r, c = np.asarray(shr.rows), np.asarray(shr.cols)
        R, v = np.asarray(shr.Rs, dtype=int), np.asarray(shr.vals)
        diag = np.arange(nw0)
        r0 = np.concatenate([r, c, diag])
        c0 = np.concatenate([c, r, diag])
        R0 = np.concatenate([R, -R, np.zeros((nw0, 3), dtype=int)])
        v0 = np.concatenate([v, np.conj(v), np.asarray(shr.on_site, dtype=complex)])

        rows, cols, Rs, vals = [], [], [], []
        for uc1 in offs:                       # one pass per sub-cell
            s1 = idx_of[tuple(uc1)] * nw0
            full_uc2 = uc1[None, :] + R0
            f2 = np.round(full_uc2 @ M_inv * 1e7) / 1e7
            newR = np.floor(f2).astype(int)
            uc2 = np.round(full_uc2 - newR @ M).astype(int)
            s2 = np.fromiter((idx_of[tuple(u)] for u in uc2), dtype=int,
                             count=len(uc2)) * nw0
            rows.append(s1 + r0)
            cols.append(s2 + c0)
            Rs.append(newR)
            vals.append(v0)
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        Rs = np.concatenate(Rs)
        vals = np.concatenate(vals)

        self.nw = nw0 * vol
        self.n_layers = int(n_layers)
        self.max_perp = int(np.abs(Rs[:, 2]).max()) if len(Rs) else 0
        self.uc = M @ np.asarray(shr.cell) if getattr(shr, "cell", None) is not None \
            else None
        # Bucket by perpendicular index once; each bucket is then a flat scatter.
        self._by_n = {}
        for n in range(0, self.max_perp + 1):
            sel = Rs[:, 2] == n
            if sel.any():
                self._by_n[n] = (rows[sel].astype(np.int64) * self.nw + cols[sel],
                                 Rs[sel][:, :2], vals[sel])

    def _h_n(self, n, k_par):
        nw = self.nw
        if n < 0:
            return self._h_n(-n, k_par).conj().T          # h_{-n} = h_n^dagger
        if n not in self._by_n:
            return np.zeros((nw, nw), dtype=complex)
        flat, Rp, v = self._by_n[n]
        d = v * np.exp(2j * np.pi * (Rp @ np.asarray(k_par, dtype=float)[:2]))
        out = (np.bincount(flat, weights=d.real, minlength=nw * nw)
               + 1j * np.bincount(flat, weights=d.imag, minlength=nw * nw))
        return out.reshape(nw, nw)

    def blocks(self, k):
        """(onsite, hopping) for the principal layer, as dense numpy arrays."""
        L, nw = self.n_layers, self.nw
        h = {n: self._h_n(n, k) for n in range(-(L - 1), 2 * L)}
        H00 = np.empty((L * nw, L * nw), dtype=complex)
        H01 = np.empty((L * nw, L * nw), dtype=complex)
        for a in range(L):
            for b in range(L):
                H00[a * nw:(a + 1) * nw, b * nw:(b + 1) * nw] = h[b - a]
                H01[a * nw:(a + 1) * nw, b * nw:(b + 1) * nw] = h[L + b - a]
        return H00, H01


class _SlabLayerBlocks:
    """Same interface, backed by a tbmodels slab — for dense/HDF5 input."""

    def __init__(self, slab_model, nw, uc, n_layers: int = 2):
        self.slab_model = slab_model
        self.nw = int(nw)
        self.n_layers = int(n_layers)
        self.uc = uc

    def blocks(self, k):
        n = self.nw * self.n_layers
        Ham = np.asarray(self.slab_model.hamilton(list(k)))
        return Ham[n:2 * n, n:2 * n].copy(), Ham[n:2 * n, 2 * n:3 * n].copy()


def _generate_surface_kpm_vector(
    slab_model: tbmodels.Model,
    direction: int,
    surface: str = "top",
    tolerance: float = 1e-4,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Random-phase vector localized on the top or bottom face of a slab."""
    coords = np.array([p[direction] for p in slab_model.pos])
    if surface == "bottom":
        target_val = np.min(coords)
    elif surface == "top":
        target_val = np.max(coords)
    else:
        raise ValueError("`surface` must be 'top' or 'bottom'.")
    indices = np.where(np.abs(coords - target_val) < tolerance)[0]
    if len(indices) == 0:
        raise RuntimeError(f"No orbitals found at the {surface!r} surface.")

    if rng is None:
        rng = np.random.default_rng()
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, size=len(indices)))
    v = np.zeros(slab_model.size, dtype=complex)
    v[indices] = phases
    return v, indices


# =====================================================================
# K-PATH HELPER  (public)
# =====================================================================

def generate_k_path(
    k_points: Sequence[Sequence[float]],
    N_path: int,
    labels: Optional[List[str]] = None,
    rec_vecs: Optional[np.ndarray] = None,
    breaks: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, ...]:
    """Generate a k-path connecting ``k_points`` with about ``N_path`` total samples.

    Parameters
    ----------
    k_points : sequence of fractional k-vectors
        High-symmetry nodes the path visits, in order. Path segments
        between consecutive nodes are sampled in proportion to their
        Cartesian length when ``rec_vecs`` is supplied, else uniformly.
    N_path : int
        Approximate total number of samples across all segments.
    labels : list of str, optional
        Display labels for the nodes (e.g. ``[r"$\\Gamma$", "K", "M"]``).
    rec_vecs : ndarray of shape (3, 3), optional
        Reciprocal lattice vectors. If provided, segment lengths are
        measured in Cartesian (1/Å) space — otherwise they default to
        fractional length, which can over/undersample anisotropic cells.
    breaks : sequence of int, optional
        Node indices that OPEN a new branch of a discontinuous path (as
        returned by `_seekpath_auto_path`). The segment arriving at such a
        node is a zero-width junction: it contributes no path length and no
        interpolated samples, and the junction pair shares one x position.

    Returns
    -------
    k_vec : ndarray of shape (N, 3)
        Sampled k-points along the path.
    k_dist : ndarray of shape (N,)
        Cumulative path length at each sample (for plotting the x-axis
        of a band-structure figure).
    k_node : ndarray of shape (len(k_points),)
        Cumulative path length at each high-symmetry node (for x-tick
        positions on a band-structure figure).
    sample_breaks : ndarray of int — ONLY returned when `breaks` is not None
        Indices into k_vec/k_dist where a new branch starts (use to split
        line drawing at discontinuities).
    """
    k_points = np.array(k_points)
    num_nodes = len(k_points)
    if num_nodes < 2:
        raise ValueError("At least two k-points are required.")
    if labels is not None and len(labels) != num_nodes:
        raise ValueError("Number of labels must match the number of k-points.")

    break_set = set(int(b) for b in breaks) if breaks is not None else set()
    bad = [b for b in break_set if b < 1 or b >= num_nodes]
    if bad:
        raise ValueError(f"`breaks` indices out of range [1, {num_nodes - 1}]: {bad}")

    lengths = []
    for i in range(num_nodes - 1):
        if (i + 1) in break_set:
            # Zero-width junction between two branches.
            lengths.append(0.0)
            continue
        diff = k_points[i + 1] - k_points[i]
        if rec_vecs is not None:
            diff = np.dot(diff, rec_vecs)
        lengths.append(np.linalg.norm(diff))
    lengths = np.array(lengths)
    total_length = np.sum(lengths)

    # One end-inclusive node per branch; distribute the rest by length.
    n_branches = 1 + len(break_set)
    n_alloc = max(N_path - n_branches, num_nodes - 1 - len(break_set))
    n_per_seg = np.round((lengths / max(total_length, 1e-30)) * n_alloc).astype(int)
    real = lengths > 0
    n_per_seg[~real] = 0
    n_per_seg[real & (n_per_seg < 1)] = 1
    if real.any():
        last_real = int(np.where(real)[0][-1])
        n_per_seg[last_real] = max(
            1, n_per_seg[last_real] + (n_alloc - int(np.sum(n_per_seg)))
        )

    k_vec  = []
    k_dist = []
    k_node = [0.0]
    sample_breaks = []
    current = 0.0
    for i in range(num_nodes - 1):
        if (i + 1) in break_set:
            # The next branch starts here, at the same x position.
            sample_breaks.append(len(k_vec))
            k_node.append(current)
            continue
        n_pts = n_per_seg[i]
        L     = lengths[i]
        # Include the end node when this segment closes a branch (or the path).
        closes = (i == num_nodes - 2) or ((i + 2) in break_set)
        k_seg    = np.linspace(k_points[i], k_points[i + 1], n_pts + 1)
        dist_seg = np.linspace(current, current + L, n_pts + 1)
        if not closes:
            k_seg, dist_seg = k_seg[:-1], dist_seg[:-1]
        k_vec.extend(k_seg)
        k_dist.extend(dist_seg)
        current += L
        k_node.append(current)

    if breaks is None:
        return np.array(k_vec), np.array(k_dist), np.array(k_node)
    return (np.array(k_vec), np.array(k_dist), np.array(k_node),
            np.array(sample_breaks, dtype=int))


# =====================================================================
# KPM CORE  (private helpers)
# =====================================================================

def _to_torch_sparse(H, device: str = "cpu") -> torch.Tensor:
    """Convert a scipy.sparse Hamiltonian (CSR-compatible) into torch.sparse_csr."""
    if sp.issparse(H):
        H = H.tocsr().astype(np.complex128)
        return torch.sparse_csr_tensor(
            torch.from_numpy(H.indptr.copy()).to(torch.int64),
            torch.from_numpy(H.indices.copy()).to(torch.int64),
            torch.from_numpy(H.data.copy()).to(torch.complex128),
            size = H.shape,
            device = device,
        )
    return torch.as_tensor(H, device=device, dtype=torch.complex128)


def _kpm_moments_scipy(H, NC: int, NR: int, psi_in=None, avg_output: bool = True,
                       dtype=np.complex64, seed: Optional[int] = None) -> np.ndarray:
    """CPU Chebyshev recursion on scipy CSR — same math, doubling trick and
    trace-scale normalization as `_kpm_1d` (see its docstring for the contract),
    and what that function calls on the CPU.

    scipy's CSR matmul beats `torch.sparse.mm` by ~3.3x here (0.167 vs 0.559 ms
    for a 208-orbital block with 8 probes), and complex64 takes another ~15%.
    KPM moments are stochastic to ~1/sqrt(NR*N) anyway, far above float32 noise
    — though it does mean `mu_0` lands within ~5e-9 of `<psi|psi>` rather than
    at machine precision, so do not gate on it more tightly than that.
    """
    N = H.shape[0]
    Hs = sp.csr_matrix(H).astype(dtype)
    if psi_in is None:
        rng = np.random.default_rng(seed)
        psi = np.exp(2j * np.pi * rng.random((N, NR))).astype(dtype)
    else:
        psi = np.asarray(psi_in, dtype=dtype)

    mu = np.zeros((NR, NC), dtype=np.float64)
    a_prev = psi                                  # alpha_0
    a_curr = Hs @ psi                             # alpha_1
    mu[:, 0] = np.real(np.einsum("ij,ij->j", psi.conj(), a_prev))
    if NC > 1:
        mu[:, 1] = np.real(np.einsum("ij,ij->j", psi.conj(), a_curr))
    mu0, mu1 = mu[:, 0].copy(), mu[:, 1].copy() if NC > 1 else np.zeros(NR)
    n = 1
    while 2 * n < NC:
        a_next = 2 * (Hs @ a_curr) - a_prev
        mu[:, 2 * n] = 2 * np.real(np.einsum("ij,ij->j", a_curr.conj(), a_curr)) - mu0
        if 2 * n + 1 < NC:
            mu[:, 2 * n + 1] = 2 * np.real(np.einsum("ij,ij->j", a_next.conj(), a_curr)) - mu1
        a_prev, a_curr = a_curr, a_next
        n += 1
    return mu.mean(axis=0) if avg_output else mu


def _kpm_1d(
    H,
    NC: int,
    NR: int,
    NH: Optional[int] = None,
    psi_in: Optional[np.ndarray] = None,
    avg_output: bool = True,
    device: str = "cpu",
) -> np.ndarray:
    """KPM moment computation using the Chebyshev "doubling trick".

    Returns the (NR-averaged, or per-vector when ``avg_output=False``) moments
    mu_n of length NC, for a Hamiltonian ALREADY rescaled into [-1, 1].

    Normalization contract
    ----------------------
    The moments are on the **trace scale**: ``mu_n`` estimates
    ``Tr[P T_n(H~)]``, where P projects onto whatever subspace the probe vectors
    span. Nothing here divides by the matrix dimension, and ``mu_0`` is
    *computed* as ``<psi|psi>`` rather than assumed — which is what makes the
    same recursion correct for every caller:

    * `BulkDOS` — probes span all N orbitals, so the DOS integrates to
      ``num_wann``: states/eV per cell, matching the exact path so that
      ``method="auto"`` cannot change the units under you.
    * `SurfaceSpectralDensity` — probes span one surface layer, so ``<psi|psi>``
      is the number of orbitals in that layer and the result is the
      layer-projected DOS ``Tr[P_surface delta(E-H)]``.
    * `local_dos` — probes span one orbital group, giving ``Tr[P_g delta(E-H)]``;
      this is why the group curves sum to the total.
    * `orbital_weights` — delta probes on a SINGLE orbital, where ``<psi|psi>``
      is 1.

    So a ``1/N`` factor inside this function would be wrong for three of the four
    callers (off by N for `orbital_weights`) and would desynchronise `BulkDOS`'s
    two engines. Normalize in the caller, where the meaning of "per what" is
    known. The sibling `OPT_API/kpm.py` divides by ``num_random * D`` instead and
    is also correct — it is a bulk-only function whose contract is DOS per state.

    Probe vectors must be unit-MODULUS random phases, ``exp(2*pi*i*u)`` with
    ``u`` REAL uniform, so that ``E[|psi><psi|] = I``. Drawing ``u`` from
    ``torch.rand`` with a COMPLEX dtype gives complex uniforms, hence a random
    magnitude ``exp(-2*pi*Im u)``: the estimator then converges to ``c*Tr A``
    with ``c = E|z|^2 = (1-exp(-4*pi))/(4*pi) ~ 0.0796``.

    See ``tests/test_kpm_dos.py``, which pins each of these properties.
    """
    # On CPU the scipy CSR recursion is ~3.3x faster than torch.sparse.mm for
    # these block sizes; the torch path stays for GPU/MPS.
    if str(device) == "cpu" and not torch.is_tensor(H):
        return _kpm_moments_scipy(H, NC=NC, NR=NR, psi_in=psi_in,
                                  avg_output=avg_output)

    dtype = torch.complex128
    if not torch.is_tensor(H):
        H = _to_torch_sparse(H, device=device)
    else:
        H = H.to(device=device, dtype=dtype)

    if NH is None:
        NH = H.shape[0]

    if psi_in is None:
        # Random-PHASE probes: exp(2*pi*i*u) with u REAL uniform, so |psi_i| = 1
        # and E[|psi><psi|] = I, which is what makes <psi|A|psi> an unbiased
        # estimator of Tr A. Drawing u from torch.rand with a COMPLEX dtype (as
        # this line used to) gives complex uniforms, so exp(2*pi*i*u) carries a
        # random magnitude exp(-2*pi*Im u): the probes then estimate c*Tr A with
        # c = E|z|^2 = (1-exp(-4*pi))/(4*pi) ~ 0.0796, i.e. every DOS came out
        # ~12.6x too small.
        phase = torch.rand((NH, NR), device=device, dtype=torch.float64)
        psi = torch.exp(2j * torch.pi * phase).to(dtype)
    else:
        psi = torch.as_tensor(psi_in, device=device, dtype=dtype)

    mu_all = torch.zeros((NR, NC), dtype=dtype, device="cpu")

    # alpha_n = T_n(H)|psi>. Start with alpha_0 = |psi>, alpha_1 = H|psi>.
    alpha_prev = psi.clone()                       # alpha_0
    alpha_curr = torch.sparse.mm(H, alpha_prev)    # alpha_1

    # mu_0 = <psi|psi>, NOT 1. The probes are unit-MODULUS random phases, so
    # <psi|psi> = NH and E[|psi><psi|] = I, i.e. <psi|A|psi> estimates Tr A.
    # Hard-coding mu_0 = 1 while every other moment sits on the trace scale is
    # what made the reconstructed DOS negative: the doubling relations below
    # subtract mu_0 from every even moment, so each was off by (<psi|psi> - 1).
    # Surface-localized probes (a face projector P) give <psi|psi> = #orbitals
    # in that layer and the same expression then yields Tr(P delta(E-H)) — the
    # layer LDOS — so computing mu_0 rather than assuming it keeps both callers
    # correct.
    mu_all[:, 0] = torch.sum(torch.conj(psi) * psi, dim=0).cpu()
    mu_all[:, 1] = torch.sum(torch.conj(psi) * alpha_curr, dim=0).cpu()

    # Doubling trick: two moments per sparse product.
    #   mu_{2n}   = 2<alpha_n|alpha_n>     - mu_0
    #   mu_{2n+1} = 2<alpha_{n+1}|alpha_n> - mu_1
    # The odd relation needs alpha_{n+1} (the vector just produced), not
    # alpha_{n-1}; pairing it with alpha_prev shifted every odd moment by two
    # slots and made mu_3 a verbatim copy of mu_1.
    mu0_dev = mu_all[:, 0].to(device)
    mu1_dev = mu_all[:, 1].to(device)
    n = 1
    while 2 * n < NC:
        alpha_next = 2 * torch.sparse.mm(H, alpha_curr) - alpha_prev   # alpha_{n+1}

        dot_nn   = torch.sum(torch.conj(alpha_curr) * alpha_curr, dim=0)
        dot_n1n  = torch.sum(torch.conj(alpha_next) * alpha_curr, dim=0)

        mu_all[:, 2 * n] = (2 * dot_nn - mu0_dev).cpu()
        if 2 * n + 1 < NC:
            mu_all[:, 2 * n + 1] = (2 * dot_n1n - mu1_dev).cpu()

        alpha_prev = alpha_curr
        alpha_curr = alpha_next
        n += 1

    if avg_output:
        return mu_all.mean(dim=0).real.numpy()
    return mu_all.numpy()


def _jackson_kernel(n, NC: int, device: str = "cpu") -> torch.Tensor:
    NC_t = torch.tensor(NC, dtype=torch.float64, device=device)
    phi  = torch.pi / (NC_t + 1.0)
    n    = torch.as_tensor(n, dtype=torch.float64, device=device)
    return ((NC_t - n + 1.0) * torch.cos(n * phi)
            + torch.sin(n * phi) / torch.tan(phi)) / (NC_t + 1.0)


def _dos_reconstruct(
    mu: np.ndarray,
    H_rescale_factor: float,
    E_range: Tuple[float, float] = None,
    N_tilde: int = 0,
    NC: Optional[int] = None,
    device: str = "cpu",
    center: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Chebyshev reconstruction of the DOS from KPM moments.

    Trimmed version of the notebook's `dos()` (drops the unused `dE_order`
    derivative branch). Returns (energy grid, DOS) as NumPy arrays.

    `center` is the spectral centre b used when the moments were taken from
    (H - b)/a. It matters for these Wannier models: semicore states put the
    spectrum at e.g. [-113, +33] eV for Cu, so rescaling by max|E| wastes a
    third of the Chebyshev resolution on empty spectrum, while centring gives
    a = 73 eV instead of 114 eV — a 1.6x finer DOS for the same cost.
    """
    mu = torch.as_tensor(mu, device=device).to(torch.complex128)
    if NC is None or NC == 0:
        NC = len(mu)
    else:
        NC = min(NC, len(mu))

    a = float(H_rescale_factor)
    if N_tilde == 0:
        N_tilde = NC * 2
    if E_range is None:
        E_range = (-a + 0.01, a - 0.01)
    E_grid = torch.linspace(E_range[0], E_range[1], N_tilde + 1,
                            device=device, dtype=torch.float64)

    # Stay clear of the spectral edges: the reconstruction carries a
    # 1/sqrt(1-x^2) factor, so a grid point landing at |x| -> 1 blows up (a
    # window reaching the band edge produced 1e95 before this guard). KPM has no
    # information finer than ~1/NC anyway, so trimming that sliver costs nothing.
    edge  = max(1e-6, 2.0 / max(int(NC), 1))
    mask  = torch.abs(E_grid - float(center)) < a * (1.0 - edge)
    E_val = E_grid[mask]

    n_idx    = torch.arange(NC, device=device)
    g_n      = _jackson_kernel(n_idx, NC, device=device)
    h_n      = torch.full((NC,), 2.0, dtype=torch.float64, device=device)
    h_n[0]   = 1.0
    mu_tilde = mu[:NC].real * g_n * h_n

    x = (E_val - float(center)) / a
    theta = torch.acos(x)
    cos_n_theta = torch.cos(n_idx.unsqueeze(1).double() * theta.unsqueeze(0))
    sum_tn = torch.sum(mu_tilde.unsqueeze(1) * cos_n_theta, dim=0)
    denom  = a * torch.pi * torch.sqrt(1 - x ** 2)
    rho_e  = sum_tn / denom

    rho_full = torch.zeros(E_grid.shape, dtype=torch.float64, device=device)
    rho_full[mask] = rho_e
    return E_grid.cpu().numpy(), rho_full.cpu().detach().numpy()


# =====================================================================
# LOPEZ-SANCHO RECURSION  (private)
# =====================================================================

@_lazy_no_grad
def _recursion_torch(
    onsiteH: torch.Tensor,
    HoppH:   torch.Tensor,
    w: float,
    NN: int,
    eps: float,
    delta: float = 0.0,
    I: Optional[torch.Tensor] = None,
    tol: float = 1e-10,
) -> Tuple[float, float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lopez-Sancho decimation for a (onsite, hopping) block pair.

    Returns (A_L, A_R, HL, HR, HB) — the surface spectral densities at
    the left and right ends plus the renormalized matrices.

    ``NN`` is a MAXIMUM: each iteration doubles the number of layers folded in,
    so the couplings fall off super-exponentially and the loop exits as soon as
    both are below ``tol``. Run to a fixed small count instead and the answer is
    simply the wrong one — a semi-infinite lead truncated to 2^NN layers.

    Optimization vs notebook: accepts a pre-allocated identity matrix `I`
    so callers that loop over many (k, w) pairs don't allocate it per
    step. If None, allocate locally.
    """
    dim    = onsiteH.shape[0]
    device = onsiteH.device
    dtype  = onsiteH.dtype
    if I is None:
        I = torch.eye(dim, device=device, dtype=dtype)

    HB    = onsiteH.clone()
    HL    = onsiteH.clone()
    HR    = onsiteH.clone()
    alpha = HoppH.clone()
    beta  = HoppH.conj().T

    z = torch.tensor(w + 1j * eps, device=device, dtype=dtype)

    for _ in range(NN):
        A         = z * I - HB
        GB_beta   = torch.linalg.solve(A, beta)
        GB_alpha  = torch.linalg.solve(A, alpha)
        agb       = alpha @ GB_beta
        bga       = beta  @ GB_alpha
        HL        = HL + agb
        HR        = HR + bga
        HB        = HB + agb + bga      # increments only — see the batched variant
        alpha     = alpha @ GB_alpha
        beta      = beta  @ GB_beta
        if (alpha.abs().max() < tol) and (beta.abs().max() < tol):
            break

    if delta != 0:
        HL = HL + delta * I
        HR = HR + delta * I

    GL = torch.linalg.solve(z * I - HL, I)
    GR = torch.linalg.solve(z * I - HR, I)
    AL = (-torch.imag(torch.trace(GL)) / torch.pi).item()
    AR = (-torch.imag(torch.trace(GR)) / torch.pi).item()
    return AL, AR, HL, HR, HB


@_lazy_no_grad
def _recursion_torch_batched(
    onsiteH_b: torch.Tensor,
    HoppH_b:   torch.Tensor,
    w_b:       torch.Tensor,
    NN: int,
    eps: float,
    delta: float = 0.0,
    I: Optional[torch.Tensor] = None,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched Lopez-Sancho — runs `B` independent recursions in lock-step.

    For each batch index ``b`` this is mathematically identical to one
    call of :func:`_recursion_torch` with arguments
    ``(onsiteH_b[b], HoppH_b[b], w_b[b], NN, eps, delta)``.

    The win comes from collapsing ``B`` serial LAPACK calls per inner
    iteration into a single batched call, which removes per-call
    Python/dispatch overhead and lets BLAS keep its caches warm. On
    typical surface-GF problems (dim ~250, NN=8, B=100) this is a 5-10x
    end-to-end speedup over the serial version.

    Args:
        onsiteH_b: ``(B, dim, dim)`` complex tensor — onsite block for
            each batch item. All items must share dtype/device.
        HoppH_b:   ``(B, dim, dim)`` complex tensor — hopping block.
        w_b:       ``(B,)`` real or complex tensor — energies (one per
            batch item).
        NN:        MAXIMUM Lopez-Sancho iterations; the loop exits early once
            every batch item's couplings fall below ``tol``.
        eps:       Imaginary broadening (same for all items).
        delta:     Optional real shift applied to ``HL``/``HR``.
        I:         Optional pre-allocated ``(dim, dim)`` identity matrix.
        tol:       Convergence threshold on ``max|alpha|``/``max|beta|``.

    Returns:
        Tuple ``(AL, AR)`` of length-``B`` numpy arrays — the surface
        spectral densities at the left and right ends.
    """
    B, dim, _ = onsiteH_b.shape
    device = onsiteH_b.device
    dtype  = onsiteH_b.dtype
    if I is None:
        I = torch.eye(dim, device=device, dtype=dtype)
    I_b = I.unsqueeze(0)                    # (1, dim, dim) — broadcasts over B

    HB    = onsiteH_b.clone()
    HL    = onsiteH_b.clone()
    HR    = onsiteH_b.clone()
    alpha = HoppH_b.clone()
    beta  = HoppH_b.conj().transpose(-1, -2).contiguous()

    # z: complex tensor (B,) → broadcast to (B,1,1) against (dim,dim) blocks
    z      = w_b.to(device=device, dtype=dtype) + 1j * eps
    z_view = z.view(B, 1, 1)

    for _ in range(NN):
        # Single A — share its LU factorization across the two RHS by
        # stacking [β | α] horizontally into one (B, dim, 2*dim) solve.
        # That halves the number of LU factorizations per inner step,
        # which is where Lopez-Sancho actually spends its time.
        A        = z_view * I_b - HB                              # (B, dim, dim)
        rhs      = torch.cat([beta, alpha], dim=-1)               # (B, dim, 2*dim)
        GB       = torch.linalg.solve(A, rhs)                     # (B, dim, 2*dim)
        GB_beta  = GB[..., :dim]
        GB_alpha = GB[..., dim:]

        agb   = alpha @ GB_beta
        bga   = beta  @ GB_alpha
        HL    = HL + agb
        HR    = HR + bga
        # Bulk term accumulates the INCREMENTS only. `HB = HB + HL + HR` injects
        # a whole extra copy of (HL + HR) — each of which already contains the
        # on-site block and every earlier increment — per iteration, so the
        # effective bulk Hamiltonian grows without bound, g = (z-HB)^-1 is
        # over-suppressed, and the recursion settles on a converged-looking but
        # wrong surface density (measured 33% high against the Sancho-Rubio
        # reference in ru_interconnect/scripts/negf_qttools.py).
        HB    = HB + agb + bga
        alpha = alpha @ GB_alpha
        beta  = beta  @ GB_beta
        # Every batch item must have converged before stopping: they are
        # different energies and converge at different rates.
        if (alpha.abs().amax() < tol) and (beta.abs().amax() < tol):
            break

    if delta != 0:
        HL = HL + delta * I_b
        HR = HR + delta * I_b

    # Final Green's functions: factor (z·I - HL) and (z·I - HR) once each
    # and apply against the identity. broadcasting via `expand` + contiguous
    # is needed because torch.linalg.solve requires a real (not view) RHS.
    I_rhs = I_b.expand(B, dim, dim).contiguous()
    GL    = torch.linalg.solve(z_view * I_b - HL, I_rhs)
    GR    = torch.linalg.solve(z_view * I_b - HR, I_rhs)

    # Trace over the (dim, dim) tail of each batch element → (B,)
    trGL = torch.diagonal(GL, dim1=-2, dim2=-1).sum(-1)
    trGR = torch.diagonal(GR, dim1=-2, dim2=-1).sum(-1)
    AL   = (-trGL.imag / torch.pi).detach().cpu().numpy()
    AR   = (-trGR.imag / torch.pi).detach().cpu().numpy()
    return AL, AR


# =====================================================================
# WORKER: one k-point of SurfaceGreensFunction (multiprocessing)
# =====================================================================
#
# Defined at module top-level so joblib can pickle it by reference.
# The worker takes only the small (onsiteH, HoppH) slab blocks for
# this k-point — the parent process slices them out of the slab
# Hamiltonian and ships them across the pickle boundary. This avoids
# sending the (often big) slab_model itself to every worker.

def _surface_gf_kpoint_worker(
    onsiteH_np: np.ndarray,
    HoppH_np:   np.ndarray,
    energies:   np.ndarray,
    NN:         int,
    eps:        float,
    delta:      float,
    complex_dtype_str: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the batched Lopez-Sancho recursion for one k-point.

    Returns ``(AL, AR)`` — length-``Nw`` numpy arrays — the left/right
    surface spectral densities at this k.
    """
    import torch as _torch
    # One BLAS thread per worker process: with N processes already saturating
    # the cores, letting each process spin up its own thread pool oversubscribes.
    _torch.set_num_threads(1)

    dtype = _torch.complex64 if complex_dtype_str == "complex64" else _torch.complex128
    dim   = onsiteH_np.shape[0]
    oH    = _torch.as_tensor(onsiteH_np, dtype=dtype)
    hH    = _torch.as_tensor(HoppH_np,   dtype=dtype)
    w_b   = _torch.as_tensor(energies,   dtype=dtype)
    I     = _torch.eye(dim, dtype=dtype)

    B = w_b.shape[0]
    AL, AR = _recursion_torch_batched(
        oH.unsqueeze(0).expand(B, -1, -1),
        hH.unsqueeze(0).expand(B, -1, -1),
        w_b, NN, eps, delta, I=I,
    )
    return AL, AR


# =====================================================================
# UTILITY: reciprocal-lattice vectors from real-lattice rows
# =====================================================================

def _reciprocal_lattice(a_matrix: np.ndarray) -> np.ndarray:
    a1, a2, a3 = a_matrix[0], a_matrix[1], a_matrix[2]
    V = np.dot(a1, np.cross(a2, a3))
    if np.isclose(V, 0):
        raise ValueError("Real-space lattice is degenerate (zero volume).")
    return np.array([
        (2 * np.pi / V) * np.cross(a2, a3),
        (2 * np.pi / V) * np.cross(a3, a1),
        (2 * np.pi / V) * np.cross(a1, a2),
    ])


# =====================================================================
# 1) BULK DOS  (NEW — not in original notebook)
# =====================================================================

class BulkDOS:
    """k-mesh-averaged density of states, in **states/eV per cell**.

    Integrates to ``num_wann`` over the full spectrum; ``run()`` prints that sum
    rule so a normalization or windowing mistake is visible rather than
    plausible. These are spinful SOC models — each Wannier slot holds one
    electron — so do **not** apply a factor of 2.

    Two engines, chosen by size:

    * ``"exact"`` — dense ``eigvalsh`` of H(k) on the mesh, integrated by the
      **linear tetrahedron method** (the default). Far cheaper than KPM for
      ordinary cells (26-orbital Cu: 0.15 s versus 5.9 s) and at no fixed
      resolution.
    * ``"kpm"`` — Chebyshev expansion with stochastic traces. O(N) in the
      Hamiltonian, so it is the route for large cells where diagonalisation is
      hopeless; the two agree to well under one state.

    ``method="auto"`` (default) takes ``"exact"`` at or below
    ``exact_max_orbitals`` orbitals and ``"kpm"`` above.

    Input may be a ``SparseHR``, an ``.npz`` path, a ``tbmodels.Model``, or a
    path to an HDF5 / ``_hr.dat`` model. A sparse model is used **as** a sparse
    model — the dense HDF5 the API emits only for small systems is never needed.

    Construction
    ------------
        BulkDOS("wannier90_hr.npz", k_mesh=(8, 8, 8), energies=(-12, 12))
        BulkDOS(shr, method="kpm", resolution=0.05)      # 50 meV, moments sized for you

    Parameters
    ----------
    k_mesh : Gamma-centred mesh the DOS is averaged over.
    energies : ``(min, max)`` of the OUTPUT window. It does not have to contain
        the whole spectrum, but the sum rule only reaches ``num_wann`` if it does.
    method : one of ``"auto"``, ``"exact"``, ``"kpm"``.
    smearing : how the exact path turns eigenvalues into a curve — one of
        ``"tetrahedron"``, ``"gaussian"``, or ``"auto"`` (default). ``"auto"``
        takes the tetrahedron method unless you pass ``sigma`` or ``resolution``,
        which are requests for smearing, and falls back to Gaussian if the mesh
        has a direction with a single k-point (nothing to interpolate).

        Prefer the tetrahedron method. It has **no width parameter**, so a gap
        stays exactly empty instead of being filled in by the tails of states on
        either side, van Hove singularities keep their shape, and it converges
        much faster in k: on simple-cubic tight binding at an 8^3 mesh it is 65x
        closer to the converged DOS than Gaussian smearing at sigma = 0.05 eV.
        Gaussian remains the right choice when you deliberately want a smooth
        curve at a stated resolution, or on a mesh too coarse for tetrahedra.
    resolution : target energy resolution in eV. Sets the KPM moment count from
        the spectral width (``NC ~ pi*a/resolution``), or the Gaussian sigma on
        the exact path. Prefer this to guessing ``NC``: these models carry
        semicore states, so the spectrum is wide — Cu spans 146 eV, where the
        old ``NC=2048`` default resolved only ~0.2 eV near E_F.
    sigma : Gaussian broadening for the exact path (default 0.05 eV). Passing it
        selects Gaussian smearing unless ``smearing`` says otherwise.
    NC, NV : KPM moments and random probe vectors; ignored by the exact path.
    exact_max_orbitals : size at which ``"auto"`` switches to KPM.

    Run
    ---
        result = calc.run()
        result.energies, result.dos, result.figure
    """

    def __init__(
        self,
        model_or_path,
        k_mesh: Tuple[int, int, int] = (4, 4, 4),
        energies: Tuple[float, float] = (-5.0, 5.0),
        NC: int = 2048,
        NV: int = 4,
        N_tilde: Optional[int] = None,
        device: str = "cpu",
        verbose: bool = True,
        method: str = "auto",
        resolution: Optional[float] = None,
        sigma: Optional[float] = None,
        exact_max_orbitals: int = 4000,
        smearing: str = "auto",
    ):
        """method: one of "auto", "exact", "kpm".

        "exact" diagonalises H(k) on the mesh and Gaussian-broadens — exact, and
        for anything under a few thousand orbitals it is ORDERS faster than KPM
        (26-orbital cell: <1 ms/k vs ~3 s for a 2048-moment KPM, and without
        KPM's finite resolution). "kpm" is the O(N) route that wins on large
        cells. "auto" (default) picks exact when num_wann <= exact_max_orbitals.

        resolution : target energy resolution in eV. For KPM it sets the moment
        count (NC = pi*a/resolution, `a` = spectral half-width); for the exact
        path it sets the Gaussian sigma. Without it KPM keeps NC and you get
        whatever resolution that buys — which on a semicore-bearing model is
        coarse: Cu's 146 eV span at NC=2048 resolves only ~0.2 eV.
        """
        # Sparse in, sparse throughout — see _HSource.
        self._src     = _HSource(model_or_path)
        self.model    = self._src.model          # None for a sparse source
        self.num_wann = self._src.size
        self.k_mesh   = tuple(int(x) for x in k_mesh)
        self.energies = tuple(float(x) for x in energies)
        self.NC       = int(NC)
        self.NV       = int(NV)
        self.N_tilde  = int(N_tilde) if N_tilde is not None else 2 * self.NC
        self.device   = device
        self.verbose  = bool(verbose)
        self.resolution = float(resolution) if resolution else None
        self.sigma    = float(sigma) if sigma else None
        self.exact_max_orbitals = int(exact_max_orbitals)
        if smearing not in ("auto", "tetrahedron", "gaussian"):
            raise ValueError(
                f"smearing must be 'auto', 'tetrahedron' or 'gaussian'; got {smearing!r}")
        self.smearing = smearing
        self._smearing_used = None
        if method not in ("auto", "exact", "kpm"):
            raise ValueError(f"method must be 'auto', 'exact' or 'kpm'; got {method!r}")
        self.method = ("exact" if self.num_wann <= self.exact_max_orbitals else "kpm") \
            if method == "auto" else method

    def _H(self, k, dense: bool):
        """H(k) for one k-point, Hermitised. Sparse CSR unless `dense`."""
        return self._src.hk(k, dense=dense)

    def _spectral_bounds(self, ks, n_sample: int = 8):
        return spectral_bounds(self._src, ks, n_sample=n_sample)

    def _resolve_smearing(self):
        """Which broadening the exact path will actually use, and why."""
        if self.smearing != "auto":
            return self.smearing      # explicit: tetrahedron_dos raises if the mesh is unusable
        # An explicit sigma/resolution is a request for smearing; otherwise the
        # tetrahedron method, which needs no width at all.
        if self.sigma or self.resolution:
            return "gaussian"
        if min(self.k_mesh) < 2:
            if self.verbose:
                print(f"[BulkDOS] k_mesh {self.k_mesh} has a direction with one point, "
                      f"which leaves nothing to interpolate — falling back to Gaussian "
                      f"smearing. Use at least 2 k-points per direction for tetrahedra.")
            return "gaussian"
        return "tetrahedron"

    def _run_exact(self, ks):
        """Dense eigvalsh per k, then tetrahedron integration (or Gaussian
        smearing if asked for). states/eV/cell."""
        E = np.linspace(self.energies[0], self.energies[1], self.N_tilde + 1)
        iter_ks = tqdm(ks, desc="Bulk DOS (exact)") if self.verbose else ks
        eigs = np.asarray([np.linalg.eigvalsh(self._H(k, dense=True)) for k in iter_ks])
        self._spectral = (float(eigs.min()), float(eigs.max()))

        mode = self._resolve_smearing()
        self._smearing_used = mode
        if mode == "tetrahedron":
            dos = tetrahedron_dos(eigs.reshape(self.k_mesh + (-1,)), E,
                                  lattice=self._src.uc)
            self._resolution_used = None
        else:
            sigma = self.sigma or self.resolution or 0.05
            dos = broaden(eigs.ravel(), E, sigma) / len(ks)
            self._resolution_used = sigma
        return E, dos

    def _run_kpm(self, ks):
        """Chebyshev/KPM with ONE global rescaling for the whole mesh, so the
        moments can be averaged and reconstructed once instead of running a
        [N_tilde x NC] cosine transform per k-point."""
        a, b, lo, hi = self._spectral_bounds(ks)
        NC = self.NC
        if self.resolution:
            NC = int(max(64, 2 * np.ceil(np.pi * a / self.resolution / 2)))
        self._spectral = (lo, hi)
        self._resolution_used = np.pi * a / NC
        if self.verbose:
            print(f"[BulkDOS] spectrum [{lo:.2f}, {hi:.2f}] eV -> a={a:.2f}, b={b:.2f}; "
                  f"NC={NC} gives ~{1000 * self._resolution_used:.0f} meV resolution")

        mu = np.zeros(NC, dtype=np.float64)
        iter_ks = tqdm(ks, desc="Bulk DOS (KPM)") if self.verbose else ks
        for k in iter_ks:
            H = self._H(k, dense=False).tocsr()
            H_resc = (H - b * sp.identity(H.shape[0], dtype=H.dtype, format="csr")) / a
            mu += _kpm_1d(H_resc, NC=NC, NR=self.NV, avg_output=True, device=self.device)
        mu /= len(ks)
        E, dos = _dos_reconstruct(mu, a, E_range=self.energies, N_tilde=self.N_tilde,
                                  NC=NC, device=self.device, center=b)
        return E, np.nan_to_num(dos, nan=0.0)

    def run(self) -> BulkDOSResult:
        kx_n, ky_n, kz_n = self.k_mesh
        ks = np.stack(np.meshgrid(
            np.arange(kx_n) / kx_n,
            np.arange(ky_n) / ky_n,
            np.arange(kz_n) / kz_n,
            indexing="ij",
        ), axis=-1).reshape(-1, 3)

        if self.method == "exact":
            energies, dos = self._run_exact(ks)
        else:
            energies, dos = self._run_kpm(ks)

        # Sum rule: the DOS is states/eV/cell, so it must integrate to the
        # number of Wannier functions. Reporting it makes a silent
        # normalization or truncation error visible instead of plausible.
        if self.verbose:
            total = float(trapezoid(dos, energies))
            span = (energies[0] <= self._spectral[0]) and (energies[-1] >= self._spectral[1])
            note = "" if span else "  (window clips the spectrum, so < num_wann is expected)"
            how = f"{self.method}" + (f"/{self._smearing_used}" if self._smearing_used else "")
            print(f"[BulkDOS] {how}: integral {total:.3f} states "
                  f"vs num_wann {self.num_wann}{note}")

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(energies, dos, lw=1.5)
        ax.set_xlabel("E (eV)", fontsize=14)
        ax.set_ylabel("DOS (states/eV/cell)", fontsize=14)
        ax.set_xlim(self.energies)
        ax.grid(alpha=0.3)
        plt.close(fig)

        return BulkDOSResult(energies=energies, dos=dos, figure=fig)


# =====================================================================
# 2) SURFACE SPECTRAL DENSITY (KPM)
# =====================================================================

class SurfaceSpectralDensity:
    """Surface DOS along a k-path via KPM, for top and bottom surfaces.

    Construction::

        SurfaceSpectralDensity(
            model_or_path, surface=np.eye(3), LZ=5,
            energies=(E_F-1, E_F+1),
            k_path=[[0,0,0], [0,0,0.5], ...],
            k_labels=None, N_path=101, NC=2**12, NV=4,
            device='cpu',
        )

    `surface` is a 3x3 integer matrix passed to `_reorient_model`. Use
    `np.eye(3)` to leave the unit cell unchanged. `LZ` is the slab
    thickness in unit-cell layers along the (post-reorient) z-axis.
    `energies` is ``(emin, emax)`` or an energy grid (e.g. ``np.linspace(-2, 2, 101)``); a grid's
    range is used for the reconstruction and the result is returned on that grid.
    """

    def __init__(
        self,
        model_or_path: Union[str, tbmodels.Model],
        surface: np.ndarray,
        LZ: int,
        energies: Tuple[float, float],
        k_path: Sequence[Sequence[float]],
        k_labels: Optional[List[str]] = None,
        N_path: int = 101,
        NC: int = 2 ** 12,
        NV: int = 4,
        device: str = "cpu",
        verbose: bool = True,
        rng_seed: Optional[int] = None,
    ):
        model = _load_model(model_or_path)

        # Build reoriented + slab model ONCE at construction.
        model    = _reorient_model(model, surface)
        # Flatten positions to 0 BEFORE building the supercell. This is load
        # bearing, not cosmetic: `supercell` then places every orbital of cell
        # j at fractional j/thickness along the slab axis, which is exactly what
        # `_generate_surface_kpm_vector` keys on to pick out a single surface
        # layer (and what makes the orbital ordering cell-major, which the
        # Lopez-Sancho classes slice by index).
        model.pos = 0 * np.array(model.pos)
        slab_model = _remove_periodicity(model, direction=2, thickness=LZ)

        # K-path
        k_vec, k_dist, k_node = generate_k_path(k_path, N_path)

        # Surface random-phase vectors (one set per surface, NV vectors each).
        rng = np.random.default_rng(rng_seed)
        top_vecs = []
        bot_vecs = []
        for _ in range(NV):
            v_top, _ = _generate_surface_kpm_vector(slab_model, direction=2,
                                                    surface="top", rng=rng)
            v_bot, _ = _generate_surface_kpm_vector(slab_model, direction=2,
                                                    surface="bottom", rng=rng)
            top_vecs.append(v_top)
            bot_vecs.append(v_bot)
        self._top_psi = np.transpose(np.array(top_vecs))      # [NH, NV]
        self._bot_psi = np.transpose(np.array(bot_vecs))      # [NH, NV]

        # Node positions for x-axis labels.
        node_index = [0]
        for n in range(1, len(k_path) - 1):
            frac = k_node[n] / k_node[-1]
            node_index.append(int(round(frac * (N_path - 1))))
        node_index.append(N_path - 1)

        self.slab_model = slab_model
        self.k_vec      = k_vec
        self.k_dist     = k_dist
        self.k_node     = k_node
        self.node_index = node_index
        self.k_labels   = k_labels
        # Accept (emin, emax) or a full grid like the GF path's np.linspace(...): a grid
        # used to be read as its first two points only (e.g. -2..-1.96 eV).
        _E = np.asarray(energies, dtype=float).ravel()
        if _E.size < 2:
            raise ValueError("energies must be (emin, emax) or an energy grid")
        self._E_user    = np.sort(_E) if _E.size > 2 else None
        self.energies   = (float(_E.min()), float(_E.max())) if _E.size > 2 else (float(_E[0]), float(_E[1]))
        self.N_path     = N_path
        self.NC         = NC
        self.NV         = NV
        self.device     = device
        self.verbose    = verbose

    def _spectral_window(self):
        """One (a, b) rescaling for the whole k-path.

        The slab spectrum barely moves with k-parallel (measured 75.690 vs
        75.689 eV across a full path), so sampling a few k-points is enough —
        and a SHARED window is what lets every k use the same Chebyshev
        expansion. Two things this fixes versus the old per-k
        ``a = |eigsh(tol=0.25)| + 0.5``:

        * it is **centred** on the spectrum, ``(H - b)/a``, rather than divided
          by ``max|E|``. On a semicore-bearing slab that is free resolution:
          MgSe spans [-75.7, 9.4] eV, so the uncentred half-width is 1.78x the
          centred one and needed 1.78x the moments for the same resolution.
        * the margin is real. ``+0.5 eV`` on a 75.7 eV spectrum is 0.66%, and
          `eigsh` with ``tol=0.25`` is only promising 25% — any underestimate
          puts an eigenvalue outside [-1, 1] and the Chebyshev series diverges
          exponentially.
        """
        idx = np.unique(np.linspace(0, len(self.k_vec) - 1,
                                    min(8, len(self.k_vec))).astype(int))
        lo, hi = np.inf, -np.inf
        for i in idx:
            H = sp.csr_matrix(self.slab_model.hamilton(k=np.array(self.k_vec[i])))
            if H.shape[0] <= 512:
                w = np.linalg.eigvalsh(H.toarray())
                lo, hi = min(lo, w[0]), max(hi, w[-1])
            else:
                hi = max(hi, float(spla.eigsh(H, k=1, which="LA", maxiter=2000,
                                              return_eigenvectors=False, tol=1e-6)[0]))
                lo = min(lo, float(spla.eigsh(H, k=1, which="SA", maxiter=2000,
                                              return_eigenvectors=False, tol=1e-6)[0]))
        pad = 0.02 * (hi - lo)              # covers k-points that were not sampled
        return 0.5 * (hi - lo) + pad, 0.5 * (hi + lo), lo, hi

    def run(self) -> SurfaceSpectralDensityResult:
        Results_top: List[np.ndarray] = []
        Results_bot: List[np.ndarray] = []

        a_norm, centre, lo, hi = self._spectral_window()
        if self.verbose:
            print(f"[SurfaceSpectralDensity] slab spectrum [{lo:.2f}, {hi:.2f}] eV -> "
                  f"a={a_norm:.2f}, b={centre:.2f}; NC={self.NC} gives "
                  f"~{1000 * np.pi * a_norm / self.NC:.0f} meV resolution")

        # Top and bottom probes go through ONE recursion. They only differ in
        # the probe vector, and the Chebyshev recursion is driven by H, so
        # running them separately doubled the sparse matrix products — which the
        # profile put at half of total runtime.
        psi_both = np.concatenate([self._top_psi, self._bot_psi], axis=1)
        nv = self._top_psi.shape[1]

        iter_k = tqdm(self.k_vec, desc="Surface KPM (k-path)") if self.verbose else self.k_vec
        for k in iter_k:
            kp = np.array(k)
            H  = sp.csr_matrix(self.slab_model.hamilton(k=kp))
            H_resc = (H - centre * sp.identity(H.shape[0], dtype=H.dtype,
                                               format="csr")) / a_norm

            mu_all = _kpm_1d(H_resc, NC=self.NC, NR=psi_both.shape[1],
                             psi_in=psi_both, avg_output=False,
                             device=self.device)
            mu_all = np.asarray(mu_all).real
            for mu, out in ((mu_all[:nv].mean(axis=0), Results_top),
                            (mu_all[nv:].mean(axis=0), Results_bot)):
                E_grid, rho = _dos_reconstruct(
                    mu, a_norm, E_range=self.energies, NC=self.NC,
                    device=self.device, center=centre,
                )
                if self._E_user is not None:
                    rho = np.interp(self._E_user, np.asarray(E_grid), np.asarray(rho))
                out.append(rho)

        Results_top = np.nan_to_num(np.array(Results_top), nan=0.0)
        Results_bot = np.nan_to_num(np.array(Results_bot), nan=0.0)

        figure_top    = self._make_figure(Results_top,    title=None)
        figure_bottom = self._make_figure(Results_bot, title=None)

        return SurfaceSpectralDensityResult(
            k_vec=self.k_vec, k_dist=self.k_dist, k_node=self.k_node,
            energies=self._E_user if self._E_user is not None else E_grid,
            dos_top=Results_top, dos_bottom=Results_bot,
            figure_top=figure_top, figure_bottom=figure_bottom,
        )

    def _make_figure(self, data: np.ndarray, title: Optional[str] = None) -> Figure:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(np.transpose(data), cmap="coolwarm", aspect="auto")
        ax.set_ylim(0, data.shape[1])
        ax.set_ylabel("E (eV)", fontsize=16)
        ax.set_yticks(
            [0, data.shape[1] / 2, data.shape[1]],
            [self.energies[0], np.round(np.mean(self.energies), 2), self.energies[1]],
            fontsize=16,
        )
        if self.k_labels is not None:
            ax.set_xticks(self.node_index, self.k_labels, fontsize=16)
        if title:
            ax.set_title(title, fontsize=14)
        plt.close(fig)
        return fig


# =====================================================================
# 3) SURFACE GREEN'S FUNCTION (Lopez-Sancho)
# =====================================================================

class SurfaceGreensFunction:
    """Surface Green's function along a k-path via Lopez-Sancho recursion.

    Construction::

        SurfaceGreensFunction(
            model_or_path, surface=np.eye(3),
            energies=np.linspace(-1, 1, 101),
            k_path=[[0,0,0], [0,0,0.5], ...],
            N_path=101, k_labels=None,
            thickness=6, NN=30, eps=0.005, delta=0.0,
            device='cpu', chunk_size=256, n_jobs=1,
        )

    Convergence
    -----------
    ``NN`` is the MAXIMUM number of Lopez-Sancho iterations, not a fixed count:
    each one folds in twice as many layers, so the inter-layer couplings shrink
    super-exponentially and the recursion stops as soon as they are negligible
    (typically 12-15 iterations). Truncating early does not approximate a
    semi-infinite lead — it silently models a finite one, and the surface
    spectral density is then simply wrong (on random 4x4 blocks, ``NN=5`` came
    out 42-136% off the converged answer, ``NN=8`` up to 39% off).

    Performance
    -----------
    The Lopez-Sancho recursion is the bottleneck — roughly 95% of
    wall-clock time. Two knobs control how it's parallelized:

    * ``chunk_size`` (default 256): for each k-point, batches the
      energy axis through :func:`_recursion_torch_batched` so all
      energies share a single Python dispatch per Lopez-Sancho step.
      Larger chunks ⇒ less overhead, more memory. The default keeps
      peak memory bounded even for dense energy grids on thick slabs.

    * ``n_jobs`` (default 1): when set to ``-1`` or any integer ``> 1``,
      fans the k-points out across worker processes via ``joblib``.
      Each worker runs one BLAS thread to avoid oversubscription. On
      multi-core CPUs this is the biggest single win — k-points are
      fully independent, so speedup scales close to linearly with the
      number of physical cores until pickling overhead bites
      (typically beyond ~16 workers on this problem class).

    Typical recipe: ``SurfaceGreensFunction(model, ..., n_jobs=-1)``.
    """

    def __init__(
        self,
        model_or_path: Union[str, tbmodels.Model],
        surface: np.ndarray,
        energies: Sequence[float],
        k_path: Sequence[Sequence[float]],
        N_path: int = 101,
        k_labels: Optional[List[str]] = None,
        thickness: int = 6,
        NN: int = 30,
        eps: float = 0.005,
        delta: float = 0.0,
        device: str = "cpu",
        verbose: bool = True,
        chunk_size: int = 256,
        n_jobs: int = 1,
    ):
        # Sparse in -> stay sparse: build the layer blocks straight from H(R)
        # instead of converting, reorienting, building a supercell and
        # densifying one (thickness*nw)^2 matrix per k-point.
        _shr = _sparse_hr_or_none(model_or_path)
        if _shr is not None:
            self._layers = _SparseLayerBlocks(_shr, surface, n_layers=2)
            _check_principal_layer(self._layers.max_perp, thickness)
            if self._layers.uc is not None:      # slab cell: a3 spans the whole slab
                self._layers.uc = np.asarray(self._layers.uc, dtype=float).copy()
                self._layers.uc[2] *= thickness
            self.slab_model = None
            self.num_wann = self._layers.nw
        else:
            model     = _reorient_model(_load_model(model_or_path), surface)
            model.pos = 0 * np.array(model.pos)
            _check_principal_layer(
                max((abs(int(R[2])) for R in model.hop), default=0), thickness)
            self.slab_model = _remove_periodicity(model, direction=2, thickness=thickness)
            self.num_wann   = len(model.pos)
            self._layers = _SlabLayerBlocks(self.slab_model, self.num_wann,
                                            self.slab_model.uc, n_layers=2)

        k_vec, k_dist, k_node = generate_k_path(k_path, N_path)
        node_index = [0]
        for n in range(1, len(k_path) - 1):
            frac = k_node[n] / k_node[-1]
            node_index.append(int(round(frac * (N_path - 1))))
        node_index.append(N_path - 1)

        self.k_vec      = k_vec
        self.k_dist     = k_dist
        self.k_node     = k_node
        self.node_index = node_index
        self.k_labels   = k_labels
        self.energies   = np.asarray(energies, dtype=float)
        self.thickness  = thickness
        self.NN         = int(NN)
        self.eps        = float(eps)
        self.delta      = float(delta)
        self.verbose    = bool(verbose)
        self.chunk_size = int(chunk_size)
        self.n_jobs     = int(n_jobs)

        # Configure torch device + dtype once.
        try:
            self.device = torch.device(device)
        except Exception:
            self.device = torch.device("cpu")
        self.dtype = torch.complex64 if str(self.device) == "mps" else torch.complex128

        # Pre-allocate the identity tensor for Lopez-Sancho (same shape
        # for every k, every w — major iteration is over k * w * NN).
        dim     = 2 * self.num_wann
        self._I = torch.eye(dim, device=self.device, dtype=self.dtype)

    def run(self) -> SurfaceGreensFunctionResult:
        Nk = len(self.k_vec)
        Nw = len(self.energies)
        nwl = self.num_wann

        Left  = np.zeros((Nk, Nw))
        Right = np.zeros((Nk, Nw))

        # ---- Parallel path: fan out k-points across worker processes ----
        if self.n_jobs != 1:
            try:
                from joblib import Parallel, delayed
            except ImportError as e:
                raise ImportError(
                    "n_jobs > 1 requires `joblib`. Install it with "
                    "`pip install joblib`, or set n_jobs=1 to run serially."
                ) from e

            # Build the small (onsiteH, HoppH) slab blocks in the parent —
            # cheap (~ms per k) and avoids pickling the full slab_model
            # across the process boundary.
            blocks = []
            for k in self.k_vec:
                blocks.append(self._layers.blocks(k))

            dtype_str = "complex64" if self.dtype == torch.complex64 else "complex128"
            energies_np = np.asarray(self.energies)
            results = Parallel(
                n_jobs=self.n_jobs,
                backend="loky",
                verbose=10 if self.verbose else 0,
            )(
                delayed(_surface_gf_kpoint_worker)(
                    oH, hH, energies_np, self.NN, self.eps, self.delta, dtype_str,
                )
                for (oH, hH) in blocks
            )
            for ik, (AL, AR) in enumerate(results):
                Left [ik] = AL
                Right[ik] = AR

        # ---- Serial path: batched recursion, energy-chunked ----
        else:
            # Pre-cast the energy grid once — re-used at every k-point.
            w_b = torch.as_tensor(self.energies, device=self.device, dtype=self.dtype)

            # Chunk the energy axis so peak memory stays bounded for large
            # slab dimensions. Each batch item holds ~6 dim^2-sized complex
            # matrices in flight; the default chunk keeps that under ~4 GB
            # at dim=500 and is essentially "no chunking" for typical runs.
            chunk = max(1, int(self.chunk_size))

            iter_k = tqdm(enumerate(self.k_vec), total=Nk, desc="Surface GF") \
                     if self.verbose else enumerate(self.k_vec)
            for ik, k in iter_k:
                oH, hH = self._layers.blocks(k)
                onsiteH = torch.as_tensor(oH, device=self.device, dtype=self.dtype)
                HoppH   = torch.as_tensor(hH, device=self.device, dtype=self.dtype)

                # Batch the recursion over all (or a chunk of) energies. The
                # slab blocks are constant across energies for a given k, so
                # broadcasting them is essentially free vs. re-stacking.
                for w_start in range(0, Nw, chunk):
                    w_end  = min(w_start + chunk, Nw)
                    B      = w_end - w_start
                    onsite_b = onsiteH.unsqueeze(0).expand(B, -1, -1)
                    hopp_b   = HoppH.unsqueeze(0).expand(B, -1, -1)
                    AL, AR = _recursion_torch_batched(
                        onsite_b, hopp_b, w_b[w_start:w_end],
                        self.NN, self.eps, self.delta, I=self._I,
                    )
                    Left [ik, w_start:w_end] = AL
                    Right[ik, w_start:w_end] = AR

        Left  = np.nan_to_num(Left,  nan=0.0)
        Right = np.nan_to_num(Right, nan=0.0)

        figure_top    = self._make_figure(Right, title=None)
        figure_bottom = self._make_figure(Left,  title=None)

        return SurfaceGreensFunctionResult(
            k_vec=self.k_vec, k_dist=self.k_dist, k_node=self.k_node,
            energies=self.energies,
            spectral_top=Right, spectral_bottom=Left,
            figure_top=figure_top, figure_bottom=figure_bottom,
        )

    def _make_figure(self, data: np.ndarray, title: Optional[str] = None) -> Figure:
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(np.transpose(data), cmap="coolwarm", aspect="auto")
        ax.set_ylim(0, len(self.energies))
        ax.set_ylabel("E (eV)", fontsize=16)
        ax.set_yticks(
            [0, len(self.energies) / 2, len(self.energies)],
            [float(np.min(self.energies)),
             float(np.round(np.mean(self.energies), 1)),
             float(np.max(self.energies))],
            fontsize=16,
        )
        fig.colorbar(im, ax=ax)
        if self.k_labels is not None:
            ax.set_xticks(self.node_index, self.k_labels, fontsize=16)
        if title:
            ax.set_title(title, fontsize=14)
        plt.close(fig)
        return fig


# =====================================================================
# 4) FERMI-ARC MAP (2D k-grid Lopez-Sancho)
# =====================================================================

class FermiArcMap:
    """Surface spectral function at a SINGLE energy on a 2D k-grid.

    Same Lopez-Sancho machinery as ``SurfaceGreensFunction``, but the
    k-grid is the 2D BZ slice at ``k_z = 0`` (post-reorient), spanning
    ``[-0.5, 0.5]`` in both ``k_x`` and ``k_y``. Produces four matplotlib
    figures: raw and griddata-interpolated maps for both surfaces.
    """

    def __init__(
        self,
        model_or_path: Union[str, tbmodels.Model],
        surface: np.ndarray,
        energy: float,
        Nx: int,
        Ny: int,
        thickness: int = 6,
        NN: int = 30,
        eps: float = 0.005,
        delta: float = 0.0,
        device: str = "cuda",
        verbose: bool = True,
        chunk_size: int = 128,
        n_jobs: int = 1,
    ):
        # Sparse in -> stay sparse: build the layer blocks straight from H(R)
        # instead of converting, reorienting, building a supercell and
        # densifying one (thickness*nw)^2 matrix per k-point.
        _shr = _sparse_hr_or_none(model_or_path)
        if _shr is not None:
            self._layers = _SparseLayerBlocks(_shr, surface, n_layers=2)
            _check_principal_layer(self._layers.max_perp, thickness)
            if self._layers.uc is not None:      # slab cell: a3 spans the whole slab
                self._layers.uc = np.asarray(self._layers.uc, dtype=float).copy()
                self._layers.uc[2] *= thickness
            self.slab_model = None
            self.num_wann = self._layers.nw
        else:
            model     = _reorient_model(_load_model(model_or_path), surface)
            model.pos = 0 * np.array(model.pos)
            _check_principal_layer(
                max((abs(int(R[2])) for R in model.hop), default=0), thickness)
            self.slab_model = _remove_periodicity(model, direction=2, thickness=thickness)
            self.num_wann   = len(model.pos)
            self._layers = _SlabLayerBlocks(self.slab_model, self.num_wann,
                                            self.slab_model.uc, n_layers=2)

        self.energy    = float(energy)
        self.Nx        = int(Nx)
        self.Ny        = int(Ny)
        self.thickness = thickness
        self.NN        = int(NN)
        self.eps       = float(eps)
        self.delta     = float(delta)
        self.verbose   = bool(verbose)
        self.chunk_size = int(chunk_size)
        self.n_jobs    = int(n_jobs)

        # Device + dtype
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.dtype  = torch.complex64 if str(self.device) == "mps" else torch.complex128

        # Cache reciprocal lattice for Cartesian k positions.
        uc = self._layers.uc
        if uc is None:
            uc = np.eye(3)
        self._kvecs_cart = _reciprocal_lattice(np.asarray(uc))

        # Pre-allocate identity for Lopez-Sancho.
        dim = 2 * self.num_wann
        self._I = torch.eye(dim, device=self.device, dtype=self.dtype)

    def run(self) -> FermiArcMapResult:
        kx_grid = np.linspace(-0.5, 0.5, self.Nx)
        ky_grid = np.linspace(-0.5, 0.5, self.Ny)

        # Flatten the 2D grid to a single list of k-points. Order is
        # (kx outer, ky inner) so the reshape back to (Nx, Ny) is clean.
        ks = np.stack(
            np.meshgrid(kx_grid, ky_grid, [0.0], indexing="ij"),
            axis=-1,
        ).reshape(-1, 3)                          # (Nx*Ny, 3)
        total = ks.shape[0]

        # Plot coordinates in the SURFACE BZ plane, not in Cartesian x/y.
        #
        # The surface BZ is spanned by b1 and b2, and that plane is not the
        # Cartesian xy-plane unless a3 happens to be perpendicular to a1 x a2.
        # Taking the x and y Cartesian components of k therefore projects the
        # 2D grid onto an arbitrary plane, and for the common fcc primitive cell
        # it collapses it onto a LINE: b1 = (-1.15, 1.15, 1.15) and
        # b2 = (1.15, -1.15, 1.15) have exactly anti-parallel in-plane parts, so
        # every k-point landed on one line and `griddata` died inside Qhull
        # ("initial simplex is flat"). Project onto an orthonormal basis of
        # span(b1, b2) instead — exact for any cell, and the usual kx/ky for an
        # orthogonal one.
        k_cart = ks @ self._kvecs_cart                    # [N, 3]
        b1, b2 = self._kvecs_cart[0], self._kvecs_cart[1]
        e1 = b1 / np.linalg.norm(b1)
        e2 = b2 - np.dot(b2, e1) * e1
        e2 = e2 / np.linalg.norm(e2)
        PosX = k_cart @ e1
        PosY = k_cart @ e2

        dim   = 2 * self.num_wann
        nwl   = self.num_wann
        # Single energy, broadcast across each batch.
        E_val = float(self.energy)

        Left_flat  = np.zeros(total)
        Right_flat = np.zeros(total)

        chunk = max(1, int(self.chunk_size))
        single_energy = np.array([E_val], dtype=float)

        # ---- Parallel path: each k-point is a tiny recursion job ----
        if self.n_jobs != 1:
            try:
                from joblib import Parallel, delayed
            except ImportError as e:
                raise ImportError(
                    "n_jobs > 1 requires `joblib`. Install it with "
                    "`pip install joblib`, or set n_jobs=1 to run serially."
                ) from e

            # Pre-build all the slab block pairs in the parent — cheap.
            blocks = []
            for k in ks:
                blocks.append(self._layers.blocks(k))

            dtype_str = "complex64" if self.dtype == torch.complex64 else "complex128"
            results = Parallel(
                n_jobs=self.n_jobs,
                backend="loky",
                verbose=10 if self.verbose else 0,
            )(
                delayed(_surface_gf_kpoint_worker)(
                    oH, hH, single_energy, self.NN, self.eps, self.delta, dtype_str,
                )
                for (oH, hH) in blocks
            )
            for ik, (AL, AR) in enumerate(results):
                Left_flat [ik] = AL[0]
                Right_flat[ik] = AR[0]

        # ---- Serial path: build (B, dim, dim) blocks per chunk, batch ----
        else:
            iter_chunks = range(0, total, chunk)
            if self.verbose:
                pbar = tqdm(total=total, desc="Fermi-arc map")

            for c_start in iter_chunks:
                c_end = min(c_start + chunk, total)
                B     = c_end - c_start

                # Build (B, dim, dim) onsite & hopping blocks. Hamiltonian
                # Block construction is per-k either way; the heavy
                # Lopez-Sancho work that follows is fully batched.
                onsite_b = torch.empty((B, dim, dim), device=self.device, dtype=self.dtype)
                hopp_b   = torch.empty((B, dim, dim), device=self.device, dtype=self.dtype)
                for b, k in enumerate(ks[c_start:c_end]):
                    oH, hH = self._layers.blocks(k)
                    onsite_b[b] = torch.as_tensor(oH, device=self.device, dtype=self.dtype)
                    hopp_b  [b] = torch.as_tensor(hH, device=self.device, dtype=self.dtype)

                w_b = torch.full((B,), E_val, device=self.device, dtype=self.dtype)
                AL, AR = _recursion_torch_batched(
                    onsite_b, hopp_b, w_b,
                    self.NN, self.eps, self.delta, I=self._I,
                )
                Left_flat [c_start:c_end] = AL
                Right_flat[c_start:c_end] = AR
                if self.verbose:
                    pbar.update(B)
            if self.verbose:
                pbar.close()

        Left  = Left_flat .reshape(self.Nx, self.Ny)
        Right = Right_flat.reshape(self.Nx, self.Ny)

        fig_top = self._raw_figure(Right)
        fig_bot = self._raw_figure(Left)     # <-- correct: bottom uses Left_Surf
        fig_top_int = self._interpolated_figure(PosX, PosY, Right.flatten())
        fig_bot_int = self._interpolated_figure(PosX, PosY, Left .flatten())

        return FermiArcMapResult(
            kx_grid=kx_grid, ky_grid=ky_grid,
            pos_x=PosX, pos_y=PosY,
            spectral_top=Right, spectral_bottom=Left,
            figure_top=fig_top, figure_bottom=fig_bot,
            figure_top_interpolated=fig_top_int,
            figure_bottom_interpolated=fig_bot_int,
        )

    def _raw_figure(self, data: np.ndarray) -> Figure:
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(np.transpose(data), cmap="coolwarm", aspect="auto")
        ax.set_ylabel(r"$k_{2}$", fontsize=16)
        ax.set_xlabel(r"$k_{1}$", fontsize=16)
        fig.colorbar(im, ax=ax)
        plt.close(fig)
        return fig

    def _interpolated_figure(self, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> Figure:
        from scipy.interpolate import griddata
        grid_x, grid_y = np.mgrid[
            float(np.min(xs)):float(np.max(xs)):100j,
            float(np.min(ys)):float(np.max(ys)):100j,
        ]
        grid_z = griddata(
            np.column_stack([xs, ys]), zs, (grid_x, grid_y), method="linear",
        )
        fig, ax = plt.subplots(figsize=(10, 8))
        contour = ax.contourf(grid_x, grid_y, grid_z, levels=50, cmap="coolwarm")
        fig.colorbar(contour, ax=ax)
        ax.set_ylabel(r"$k_{2}$", fontsize=16)
        ax.set_xlabel(r"$k_{1}$", fontsize=16)
        plt.close(fig)
        return fig


# =====================================================================
# 5) BULK BAND STRUCTURE  (manual k-path or seekpath-auto)
# =====================================================================

def _seekpath_auto_path(
    structure,
    with_time_reversal: bool = True,
    symprec: float = 1e-5,
    angle_tolerance: float = -1.0,
) -> Tuple[List[np.ndarray], List[str], List[int]]:
    """Use the `seekpath` package to determine a standard high-symmetry path.

    Parameters
    ----------
    structure : pymatgen.Structure or 3-tuple (lattice, frac_coords, atomic_numbers)
        The crystal structure to analyze. If a pymatgen.Structure is passed
        we extract the three arrays seekpath needs (lattice as 3x3 row
        matrix in Å, fractional coordinates, atomic numbers).
    with_time_reversal : bool
        Forwarded to seekpath.get_path.
    symprec, angle_tolerance : float
        Symmetry-detection tolerances forwarded to seekpath. MP/API
        structures often carry truncated lattice parameters; if seekpath
        detects a lower symmetry than expected (e.g. monoclinic for
        corundum), retry with a looser `symprec` such as 1e-3.

    Returns
    -------
    k_points : list of np.ndarray
        Fractional k-coordinates (in the reciprocal basis of the *input*
        cell) of each high-symmetry node in path order. At a path
        discontinuity BOTH endpoints are kept: the previous branch ends on
        its true final point and the next branch starts on its own first
        point.
    k_labels : list of str
        Pretty labels aligned with k_points ("GAMMA" -> Γ, "H_2" -> H
        with subscript 2, ...).
    breaks : list of int
        Indices into k_points of the nodes that OPEN a new branch (node i
        is discontinuous with node i-1). Pass to
        `generate_k_path(..., breaks=...)` so each junction gets zero path
        length and no interpolated samples.
    """
    try:
        import seekpath
    except ImportError as e:
        raise ImportError(
            "auto k-path generation requires the `seekpath` package. "
            "Install with `pip install seekpath` or "
            "`pip install \"tailwater[seekpath]\"`."
        ) from e

    # Normalize input to the (lattice, positions, types) tuple seekpath wants.
    if hasattr(structure, "lattice") and hasattr(structure, "sites"):
        # pymatgen.Structure
        lattice = np.array(structure.lattice.matrix)
        frac    = np.array([site.frac_coords for site in structure])
        nums    = np.array([site.specie.Z   for site in structure])
        struct_tuple = (lattice, frac, nums)
    elif isinstance(structure, tuple) and len(structure) == 3:
        struct_tuple = structure
    else:
        raise TypeError(
            "`structure` must be a pymatgen.Structure or a "
            "(lattice, frac_coords, atomic_numbers) tuple."
        )

    res = seekpath.get_path(
        struct_tuple,
        with_time_reversal=with_time_reversal,
        symprec=symprec,
        angle_tolerance=angle_tolerance,
    )
    point_coords = res["point_coords"]
    path = res["path"]

    # seekpath returns k-points as fractional coordinates of ITS standardized
    # primitive cell, which can differ from the input cell (supercell,
    # conventional cell, or a different primitive setting) and is expressed in
    # an "idealized" (rotated) Cartesian frame. Fractional coordinates are
    # frame-invariant, so the map into the input basis depends only on the
    # rational cell relation P with  A_prim = P @ A_input  taken WITHOUT
    # idealization (spglib no_idealize keeps the input frame):
    #     f_input = f_prim @ inv(P).T
    # For an input that already IS the standardized primitive cell, P is the
    # identity and no mapping (and no warning) is needed — regardless of how
    # the cell is oriented in Cartesian space.
    basis_map = None
    try:
        import spglib
        prim_if = spglib.standardize_cell(
            (np.asarray(struct_tuple[0], dtype=float),
             np.asarray(struct_tuple[1], dtype=float),
             np.asarray(struct_tuple[2], dtype=int)),
            to_primitive=True, no_idealize=True, symprec=symprec,
        )
    except Exception:
        prim_if = None
    if prim_if is not None:
        P = np.asarray(prim_if[0], dtype=float) @ np.linalg.inv(
            np.asarray(struct_tuple[0], dtype=float))
        if not np.allclose(P, np.eye(3), atol=1e-5):
            basis_map = np.linalg.inv(P).T
            folded = abs(np.linalg.det(P)) < 1 - 1e-6
            warnings.warn(
                "the input cell is not the seekpath-standardized primitive "
                "cell; the auto k-path was mapped into the input cell's "
                "reciprocal basis."
                + (" The input is a supercell of the primitive cell, so the "
                   "plotted bands are zone-folded." if folded else
                   " The input uses a different primitive setting; bands are "
                   "unaffected, only the k-point coordinates were re-expressed.")
                + " If the detected symmetry looks wrong (truncated lattice "
                  "parameters), retry with a looser `symprec` (e.g. 1e-3).",
                stacklevel=2,
            )

    _GREEK = {"GAMMA": r"\Gamma", "DELTA": r"\Delta",
              "SIGMA": r"\Sigma", "LAMBDA": r"\Lambda"}

    def _pretty(label: str) -> str:
        # "GAMMA" -> Γ; "H_2" -> H subscript 2; "SIGMA_0" -> Σ subscript 0.
        base, _, sub = label.partition("_")
        if base in _GREEK:
            core = _GREEK[base]
        elif sub:
            core = rf"\mathrm{{{base}}}"
        else:
            return label
        return rf"${core}_{{{sub}}}$" if sub else rf"${core}$"

    def _node(label: str) -> np.ndarray:
        k = np.asarray(point_coords[label], dtype=float)
        return k @ basis_map if basis_map is not None else k

    # Build the node list. Each seekpath segment is (start_label, end_label).
    # When two consecutive segments don't share an endpoint the path is
    # discontinuous: keep BOTH nodes and record the index of the
    # branch-opening node in `breaks`. (Merging the pair into one node would
    # silently replace the true branch endpoint with the next branch's start
    # and sample the wrong segment — e.g. X–K instead of X–U for fcc.)
    k_points: List[np.ndarray] = []
    k_labels: List[str] = []
    breaks: List[int] = []
    last_end_label: Optional[str] = None
    for (a, b) in path:
        if last_end_label is None or last_end_label != a:
            if last_end_label is not None:
                breaks.append(len(k_points))
            k_points.append(_node(a))
            k_labels.append(_pretty(a))
        k_points.append(_node(b))
        k_labels.append(_pretty(b))
        last_end_label = b

    return k_points, k_labels, breaks


class BandStructure:
    """Bulk band structure along a user-supplied or auto-generated k-path.

    Construction
    ------------
        BandStructure(model_or_path,
                      k_points=[[0,0,0], [0,0,0.5], [0.5,0.5,0]],
                      k_labels=[r"$\\Gamma$", "Z", "M"],
                      spacing=0.01)

    Or with `seekpath`-derived high-symmetry path:

        BandStructure.auto(model_or_path, structure, spacing=0.01)

    The `spacing` argument is the maximum allowed step in fractional
    reciprocal coordinates between adjacent k-points along the path
    (pass a smaller value for a denser path). The total number of
    samples is `ceil(path_length / spacing)`.

    Run
    ---
        result = bs.run()
        result.eigenvalues, result.k_dist, result.figure
    """

    def __init__(
        self,
        model_or_path: Union[str, tbmodels.Model],
        k_points: Sequence[Sequence[float]],
        k_labels: Optional[List[str]] = None,
        spacing: float = 0.01,
        fermi_level: float = 0.0,
        e_range: Optional[Tuple[float, float]] = None,
        verbose: bool = True,
        linewidth: float = 1.6,
        breaks: Optional[Sequence[int]] = None,
    ):
        # Sparse-native: a .npz / SparseHR is diagonalised through SparseHR.Hk
        # rather than converted to a dense tbmodels model first.
        self._src = _HSource(model_or_path)
        self.model = self._src.model            # None for a sparse source
        try:
            # Dense Hamiltonians are fastest for eigvalsh.
            self.model.set_sparse(False)
        except AttributeError:
            pass

        if k_points is None or len(k_points) < 2:
            raise ValueError("`k_points` must have at least two nodes.")
        if k_labels is not None and len(k_labels) != len(k_points):
            raise ValueError("`k_labels` must align 1-to-1 with `k_points`.")

        self.k_points    = [np.asarray(p, dtype=float) for p in k_points]
        self.k_labels    = list(k_labels) if k_labels is not None else None
        self.breaks      = sorted(int(b) for b in breaks) if breaks else []
        if any(b < 1 or b >= len(self.k_points) for b in self.breaks):
            raise ValueError(
                "`breaks` indices must lie in [1, len(k_points) - 1]."
            )
        self.spacing     = float(spacing)
        self.fermi_level = float(fermi_level)
        self.e_range     = e_range
        self.verbose     = bool(verbose)
        self.linewidth   = float(linewidth)

    @classmethod
    def auto(
        cls,
        model_or_path: Union[str, tbmodels.Model],
        structure,
        spacing: float = 0.01,
        fermi_level: float = 0.0,
        e_range: Optional[Tuple[float, float]] = None,
        with_time_reversal: bool = True,
        verbose: bool = True,
        linewidth: float = 1.6,
        symprec: float = 1e-5,
        angle_tolerance: float = -1.0,
    ) -> "BandStructure":
        """Build a BandStructure whose k-path is determined by `seekpath`.

        `structure` is forwarded to `_seekpath_auto_path` — either a
        pymatgen.Structure or the (lattice, frac_coords, atomic_numbers)
        tuple seekpath accepts directly. `symprec` / `angle_tolerance` are
        seekpath's symmetry-detection tolerances (loosen symprec to ~1e-3
        for structures with truncated lattice parameters).
        """
        k_points, k_labels, breaks = _seekpath_auto_path(
            structure,
            with_time_reversal=with_time_reversal,
            symprec=symprec,
            angle_tolerance=angle_tolerance,
        )
        return cls(
            model_or_path,
            k_points    = k_points,
            k_labels    = k_labels,
            breaks      = breaks,
            spacing     = spacing,
            fermi_level = fermi_level,
            e_range     = e_range,
            verbose     = verbose,
            linewidth   = linewidth,
        )

    def run(self) -> BandStructureResult:
        # ---- Determine sample count from spacing ----
        # Path length is computed in fractional reciprocal coordinates
        # (same units as the user-supplied k_points). N_path is sized
        # so every segment gets at least `ceil(L_seg / spacing)` samples.
        # Junction segments (discontinuities) contribute no length.
        break_set = set(self.breaks)
        lengths = [
            0.0 if (i + 1) in break_set else
            float(np.linalg.norm(self.k_points[i + 1] - self.k_points[i]))
            for i in range(len(self.k_points) - 1)
        ]
        total_len = sum(lengths)
        # Guard against the user passing two identical k-points
        # (zero-length path) — we still need at least two samples.
        N_path = max(2, int(np.ceil(total_len / max(self.spacing, 1e-12))))
        if self.verbose:
            print(f"[bands] path total length = {total_len:.4f}  "
                  f"-> N_path = {N_path} samples (spacing = {self.spacing})")

        # Cartesian reciprocal vectors normalize the x-axis and the
        # per-segment sample budget, so segment widths and band slopes
        # (effective masses) are not distorted by the fractional-coordinate
        # metric in anisotropic cells.
        rec_vecs = getattr(self.model, "reciprocal_lattice", None)
        if rec_vecs is None and self._src.uc is not None:
            # A SparseHR carries `cell`, not a reciprocal_lattice attribute.
            rec_vecs = _reciprocal_lattice(np.asarray(self._src.uc))

        k_vec, k_dist, k_node, sample_breaks = generate_k_path(
            self.k_points, N_path, rec_vecs=rec_vecs, breaks=self.breaks,
        )

        # ---- Sweep the path ----
        # tbmodels.Model.eigenval returns a 1-D array of eigenvalues for
        # each k. We stack them into a [N_path, num_bands] array.
        rows = []
        iter_ks = tqdm(k_vec, desc="Band structure") if self.verbose else k_vec
        for k in iter_ks:
            rows.append(self._src.eigvals(np.asarray(k, dtype=float)))
        eigenvalues = np.array(rows) - self.fermi_level

        # ---- Figure ----
        figure = self._make_figure(k_dist, k_node, eigenvalues, sample_breaks)

        return BandStructureResult(
            k_vec         = k_vec,
            k_dist        = k_dist,
            k_node        = k_node,
            k_labels      = self.k_labels or [],
            eigenvalues   = eigenvalues,
            figure        = figure,
            breaks        = list(self.breaks),
            sample_breaks = [int(s) for s in sample_breaks],
        )

    # ---- Plot helper (separated so callers can re-plot from raw data) ----
    def _make_figure(
        self,
        k_dist: np.ndarray,
        k_node: np.ndarray,
        eigenvalues: np.ndarray,
        sample_breaks: Sequence[int] = (),
    ) -> Figure:
        fig, ax = plt.subplots(figsize=(8, 6))
        # Plot every band as a separate line. Default line width matches the
        # WannierTools gnuplot bulkek convention (`w lp lw 2`) for a bolder,
        # publication-style band plot; override via BandStructure(linewidth=...).
        lw = self.linewidth
        # Draw each continuous branch separately so lines break at path
        # discontinuities instead of connecting unrelated k-points.
        bounds = [0] + [int(s) for s in sample_breaks] + [eigenvalues.shape[0]]
        for b in range(eigenvalues.shape[1]):
            for s, e in zip(bounds[:-1], bounds[1:]):
                ax.plot(k_dist[s:e], eigenvalues[s:e, b], lw=lw, c="k", alpha=1.0)
        # Merge tick labels at zero-width junctions ("U|K"): the junction pair
        # shares a single x position and a single composite tick.
        break_set = set(self.breaks)
        labels = self.k_labels or [""] * len(k_node)
        tick_x:   List[float] = []
        tick_lab: List[str] = []
        for j, x in enumerate(k_node):
            if j in break_set and tick_x:
                tick_lab[-1] = f"{tick_lab[-1]}|{labels[j]}"
            else:
                tick_x.append(float(x))
                tick_lab.append(labels[j])
        # Vertical separator at every high-symmetry node
        for x in tick_x:
            ax.axvline(x, color="0.6", lw=0.8, ls="--")
        # E_F reference line — solid and as bold as the bands (gnuplot `0 w l lw 2`)
        ax.axhline(0.0, color="red", lw=lw, ls="-")
        ax.set_xlim(float(k_dist[0]), float(k_dist[-1]))
        if self.e_range is not None:
            ax.set_ylim(*self.e_range)
        if self.k_labels:
            ax.set_xticks(tick_x)
            ax.set_xticklabels(tick_lab, fontsize=14)
        ax.set_ylabel(r"$E - E_F$ (eV)", fontsize=14)
        ax.grid(alpha=0.2, axis="y")
        plt.close(fig)
        return fig


def bulk_band_structure(
    model_or_path: Union[str, tbmodels.Model],
    k_points: Optional[Sequence[Sequence[float]]] = None,
    k_labels: Optional[List[str]] = None,
    spacing: float = 0.01,
    *,
    auto: bool = False,
    structure=None,
    fermi_level: float = 0.0,
    e_range: Optional[Tuple[float, float]] = None,
    return_raw: bool = False,
    verbose: bool = True,
    with_time_reversal: bool = True,
    linewidth: float = 1.6,
    symprec: float = 1e-5,
    breaks: Optional[Sequence[int]] = None,
):
    """Compute the bulk band structure of a tight-binding model along a k-path.

    Two modes:

      * MANUAL (default): pass `k_points` (and optionally `k_labels`).
            bulk_band_structure(model, k_points=[[0,0,0], [0,0,0.5]],
                                k_labels=[r"$\\Gamma$", "Z"])

      * AUTO  (`auto=True`): the high-symmetry path is determined by
        `seekpath` from a `structure` argument (pymatgen.Structure or a
        seekpath-format tuple)::

            bulk_band_structure(model, auto=True, structure=mp_structure)


    Parameters
    ----------
    model_or_path : str or tbmodels.Model
        Path to an HDF5 file produced by the API, or an in-memory model.
    k_points : sequence of [k1, k2, k3] in fractional reciprocal coords
        Required when `auto=False`.
    k_labels : list of str, optional
        Label per node, e.g. [r"$\\Gamma$", "M", "K", r"$\\Gamma$"].
    spacing : float
        Maximum step (in fractional reciprocal coords) between adjacent
        samples on the path. Smaller spacing = denser sampling.
    auto : bool
        If True, use seekpath to determine path + labels (overrides
        `k_points` / `k_labels`). Requires the `seekpath` package and a
        `structure` argument.
    structure : pymatgen.Structure or seekpath tuple, optional
        Required when `auto=True`.
    fermi_level : float
        Subtracted from every eigenvalue before plotting.
    e_range : (float, float), optional
        Y-axis limits for the figure.
    return_raw : bool
        If True, return the full `BandStructureResult` (with raw arrays
        AND the figure). If False (default), return only the matplotlib
        Figure.
    verbose : bool
        Toggle the tqdm progress bar.
    with_time_reversal : bool
        Passed to seekpath in auto mode.
    symprec : float, default 1e-5
        seekpath symmetry-detection tolerance (auto mode). Loosen to ~1e-3
        for structures whose lattice parameters were truncated (common for
        MP/API structures) if the detected symmetry looks wrong.
    breaks : sequence of int, optional
        Manual mode only: node indices that open a new (discontinuous)
        branch of the path. Each junction gets zero x-width, a merged
        "A|B" tick, and no line is drawn across it. In auto mode the
        breaks come from seekpath.
    linewidth : float, default 1.6
        Band line width (and E_F reference line width). The default matches
        the WannierTools gnuplot bulkek convention (`w lp lw 2`) for a bolder,
        publication-style plot; lower it (e.g. 1.0) for dense band manifolds.

    Returns
    -------
    matplotlib.figure.Figure   if return_raw is False
    BandStructureResult        if return_raw is True
    """
    if auto:
        if structure is None:
            raise ValueError("`auto=True` requires `structure=...`.")
        bs = BandStructure.auto(
            model_or_path,
            structure          = structure,
            spacing            = spacing,
            fermi_level        = fermi_level,
            e_range            = e_range,
            with_time_reversal = with_time_reversal,
            verbose            = verbose,
            linewidth          = linewidth,
            symprec            = symprec,
        )
    else:
        if k_points is None:
            raise ValueError(
                "Provide `k_points` for manual mode, or set `auto=True` "
                "and pass `structure` for seekpath-determined path."
            )
        bs = BandStructure(
            model_or_path,
            k_points    = k_points,
            k_labels    = k_labels,
            breaks      = breaks,
            spacing     = spacing,
            fermi_level = fermi_level,
            e_range     = e_range,
            verbose     = verbose,
            linewidth   = linewidth,
        )
    result = bs.run()
    return result if return_raw else result.figure


# =====================================================================
# CONVENIENCE FACADE  (optional one-shot helpers)
# =====================================================================

def run_surface_kpm_from_hdf5(hdf5_path: str, **kwargs) -> SurfaceSpectralDensityResult:
    """One-shot: build SurfaceSpectralDensity from an HDF5 path and call .run()."""
    return SurfaceSpectralDensity(hdf5_path, **kwargs).run()


def run_surface_gf_from_hdf5(hdf5_path: str, **kwargs) -> SurfaceGreensFunctionResult:
    """One-shot: build SurfaceGreensFunction from an HDF5 path and call .run()."""
    return SurfaceGreensFunction(hdf5_path, **kwargs).run()


def run_bulk_dos_from_hdf5(hdf5_path: str, **kwargs) -> BulkDOSResult:
    """One-shot: build BulkDOS from an HDF5 path and call .run()."""
    return BulkDOS(hdf5_path, **kwargs).run()


def run_fermi_arc_from_hdf5(hdf5_path: str, **kwargs) -> FermiArcMapResult:
    """One-shot: build FermiArcMap from an HDF5 path and call .run()."""
    return FermiArcMap(hdf5_path, **kwargs).run()
