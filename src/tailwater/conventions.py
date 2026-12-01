"""Conventions and units shared by every tailwater module.

Hamiltonian (``SparseHR``)
    A stored hop ``(v, i, j, R)`` is ``<i, 0|H|j, R>`` with ``R`` in units of the cell vectors. Only one of each
    ``+R / -R`` pair is stored (the Hermitian conjugate is implied); the ``R = 0`` diagonal lives in ``on_site``.
    ``H(k) = on_site + sum_hops e^{2 pi i k.R} v + h.c.`` (tbmodels convention 2: no orbital positions in the phase).

k-points
    Fractional, in the reciprocal basis of the STRUCTURE'S OWN cell (not a standardised cell).
    Cartesian ``k = f @ B`` with ``B = 2 pi A^-T`` (rows), in 1/Angstrom. See :func:`recip`.

Orbital positions
    Stored Cartesian (Angstrom) in ``SparseHR.positions``. Code that needs reduced centres inside the home cell must
    go through :func:`wrap_positions` (or ``tailwater._positions``), which moves every hop with its orbitals
    (``R' = R + n_j - n_i``). Wrapping the centres alone silently corrupts Berry-type quantities.

Spin
    Spinor basis, S_z eigenstates, orbital index = 2 * spatial + spin (26 spinor slots per atom for the current and V4.0 models,
    18 for the older INV basis). See ``tailwater.wb_helpers``.

Energy zero
    E = 0 is the Fermi level for metals and the valence-band maximum for gapped systems, as returned by the API.
    Do not re-reference by electron count unless explicitly asked to.

Units
    eV, Angstrom, THz / cm^-1 for phonons, atomic mass units for masses. Constants below are CODATA 2018.
"""
from __future__ import annotations

import numpy as np

# ---- physical constants (SI) ----
HBAR = 1.054571817e-34            # J s
KB = 1.380649e-23                 # J / K
E_CHARGE = 1.602176634e-19        # C
EPS0 = 8.8541878128e-12           # F / m
AMU = 1.66053906660e-27           # kg
ANGSTROM = 1e-10                  # m

# ---- convenient derived constants ----
KB_EV = 8.617333262e-5            # eV / K
HBAR2_OVER_ME = 7.619964          # hbar^2 / m_e in eV * Angstrom^2
EV_PER_AMU_A2 = 9.648533212e27    # 1 eV / (amu Angstrom^2) in s^-2
AMU_A2 = AMU * ANGSTROM ** 2      # amu Angstrom^2 in kg m^2
THZ_TO_CM = 33.35640951981521     # 1 THz in cm^-1
THZ_TO_MEV = 4.135667696          # 1 THz in meV
CM_TO_MEV = THZ_TO_MEV / THZ_TO_CM

# orbital shells of the 26-slot spinor basis (slot index -> shell label)
SHELL_OF_SLOT = ["s"] * 2 + ["p"] * 6 + ["d"] * 10 + ["s′"] * 2 + ["p′"] * 6
SHELL_ORDER = ["s", "p", "d", "s′", "p′"]


def recip(cell) -> np.ndarray:
    """Reciprocal lattice vectors as rows, ``B = 2 pi A^-T`` (1/Angstrom)."""
    return 2 * np.pi * np.linalg.inv(np.asarray(cell, float)).T


def k_cart(kfrac, cell) -> np.ndarray:
    """Fractional k (in the reciprocal basis of ``cell``) -> Cartesian k in 1/Angstrom."""
    return np.asarray(kfrac, float) @ recip(cell)


def k_frac(kcart, cell) -> np.ndarray:
    """Cartesian k (1/Angstrom) -> fractional k in the reciprocal basis of ``cell``."""
    return np.asarray(kcart, float) @ np.linalg.inv(recip(cell))


def kmesh(n, vacuum_axes=(), shift=False) -> np.ndarray:
    """Uniform Gamma-centred mesh of fractional k-points.

    ``n`` is an int (same along every periodic axis) or a 3-sequence. Axes listed in ``vacuum_axes`` get a single
    point (no dispersion across vacuum). ``shift=True`` offsets by half a step (Monkhorst-Pack, even n)."""
    n = [int(n)] * 3 if np.isscalar(n) else [int(x) for x in n]
    vac = set(int(a) for a in vacuum_axes)
    axes = []
    for a in range(3):
        m = 1 if a in vac else max(1, n[a])
        g = np.arange(m) / m
        if shift and m > 1:
            g = g + 0.5 / m
        axes.append(g)
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def reduced_positions(hr) -> np.ndarray:
    """Orbital centres of a SparseHR in reduced coordinates of its cell (not wrapped)."""
    if hr.positions is None or hr.cell is None:
        raise ValueError("This Hamiltonian carries no geometry (cell / positions).")
    return np.asarray(hr.positions, float) @ np.linalg.inv(np.asarray(hr.cell, float))


def wrap_positions(hr):
    """Same Hamiltonian with every orbital centre moved into the home cell [0, 1) and its hops shifted to match.

    Returns a new ``SparseHR`` whose ``positions`` are Cartesian and inside the cell, and whose hop vectors are
    ``R + n_j - n_i`` (``n_i`` the lattice shift applied to orbital ``i``). H(k) in the position-free gauge changes
    only by a diagonal phase (isospectral); the position-gauge H(k) is unchanged, which is the point."""
    from ._positions import wrap_reduced
    from .sparse import SparseHR
    tau = reduced_positions(hr)
    pos, nsh = wrap_reduced(tau)
    Rs = hr.Rs + nsh[hr.cols] - nsh[hr.rows]
    out = SparseHR(hr.num_wann, hr.on_site.copy(), hr.rows.copy(), hr.cols.copy(), Rs, hr.vals.copy(),
                   cell=hr.cell.copy(), positions=np.asarray(pos) @ np.asarray(hr.cell, float))
    _copy_meta(hr, out)
    return out


def _copy_meta(src, dst):
    for attr in ("basis", "meta"):
        v = getattr(src, attr, None)
        if v is not None:
            try:
                setattr(dst, attr, v if attr == "basis" else dict(v))
            except AttributeError:
                pass


def fermi_dirac(e, mu=0.0, kT=0.0):
    """Occupation; ``kT = 0`` gives a step (1 below mu, 0.5 at mu, 0 above)."""
    e = np.asarray(e, float)
    if kT <= 0:
        return np.where(e < mu, 1.0, np.where(e > mu, 0.0, 0.5))
    x = np.clip((e - mu) / kT, -200, 200)
    return 1.0 / (np.exp(x) + 1.0)
