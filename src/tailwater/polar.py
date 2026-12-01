"""Long-range electrostatics of polar layers for Tailwater Hamiltonians.

A Tailwater H(R) is local: every matrix element comes from the atomic environment within
a few angstrom. Inside a layer with a spontaneous polarization the model therefore predicts
flat bands — the macroscopic field of the layer's bound charges, set by its terminations or
by the polarization jump at an interface, is outside the model's reach. This module restores
it for planar geometries (slabs, superlattices, stacks) in three steps.

**Bound charges from the model's own charges.** The basis is orthogonal and every orbital sits
on its atom, so within the model the dipole of the occupied manifold is exactly
``sum_i (Z_i - n_i) z_i`` (the tight-binding Berry phase is the trace of the projected position
operator). Inside every crystalline layer the cumulative charge per area ``Q(z)`` is periodic; its
period average jumps across an interface by the bound sheet charge ``sigma = -(P_B - P_A).n``.
Terminations are counted automatically — no bulk reference and no branch choice — and an
interface DIPOLE leaves the period average unchanged, so it stays with the zero-field steps of
:mod:`tailwater.lineup` and is not counted twice. On a ZnO(0001) slab the sheet reproduces the
model's own bulk Berry-phase polarization to 1e-4 e/A (the surface theorem).

**Field.** A 1D Poisson equation along the stacking normal (periodic, or an isolated slab with
field-free vacuum).

**Self-consistent compensation.** The bound sheets and the charges the field moves enter a bare
(eps = 1) Poisson equation; the model's own electrons screen, and electrons that cross the gap
(the electronic reconstruction of a polar surface, the 2D gas at a polar interface) are part of
the induced charge. Neutral by construction.

:func:`bulk_polarization` gives the King-Smith-Vanderbilt formal polarization of a bulk cell.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

EPS0 = 8.8541878128e-12          # F/m
QE = 1.602176634e-19             # C
E_PER_A2 = QE / 1e-20            # 1 e/A^2 in C/m^2


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
def stacking_frame(cell, axis: int = 2):
    """Unit normal of the in-plane lattice vectors, in-plane area (A^2) and period along it (A)."""
    cell = np.asarray(cell, float)
    i, j = [x for x in (0, 1, 2) if x != axis]
    nrm = np.cross(cell[i], cell[j])
    A = float(np.linalg.norm(nrm))
    nrm = nrm / A
    L = float(abs(cell[axis] @ nrm))
    return nrm, A, L


def vacuum_gaps(s, L, min_gap):
    """Atom-free intervals (lo, hi) of length >= min_gap along a periodic coordinate s in [0, L)."""
    s = np.sort(np.mod(np.asarray(s, float), L))
    if len(s) == 0:
        return [(0.0, L)]
    gaps = np.diff(np.concatenate([s, [s[0] + L]]))
    return [(float(s[k]), float(s[k] + gaps[k])) for k in np.where(gaps >= min_gap)[0]]


def plane_period(s, q, ztol=0.25, qtol=0.05, min_rep=2, qabs=None):
    """Smallest period (A) of a plane sequence along s: planes are atoms within ``ztol``; a period of
    m planes is accepted when every plane's charge repeats m planes later within ``qtol`` e (relative to
    the largest plane charge; ``qabs``: an absolute tolerance instead) and the spacings repeat within
    ``ztol``. None when no period repeats ``min_rep`` times (amorphous). With q = atomic numbers and
    qabs = 0.5 this is the structural period (plane spacings and plane compositions)."""
    o = np.argsort(s)
    s, q = np.asarray(s)[o], np.asarray(q)[o]
    zp, qp = [], []
    for zi, qi in zip(s, q):
        if zp and zi - zp[-1][-1] < ztol:
            zp[-1].append(zi)
            qp[-1] += qi
        else:
            zp.append([zi])
            qp.append(qi)
    Z = np.array([np.mean(p) for p in zp])
    Q = np.array(qp)
    n = len(Z)
    for m in range(1, n // (min_rep + 1) + 1):
        dz = Z[m:] - Z[:-m]
        p = float(np.median(dz))
        if p < 0.5:
            continue
        tol = qabs if qabs is not None else qtol * max(1.0, np.abs(Q).max())
        if np.all(np.abs(dz - p) < ztol) and np.all(np.abs(Q[m:] - Q[:-m]) < tol):
            return p
    return None


@dataclass
class Region:
    """A layer (or vacuum gap) of a planar stack, [lo, hi) along the stacking coordinate."""
    label: str
    lo: float
    hi: float
    atoms: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    vacuum: bool = False
    period: Optional[float] = None
    kind: str = "gapped"

    def as_dict(self):
        return dict(label=self.label, lo=round(self.lo, 3), hi=round(self.hi, 3), n_atoms=int(len(self.atoms)),
                    vacuum=self.vacuum, period=None if self.period is None else round(self.period, 4), kind=self.kind)


def planar_regions(s, L, groups: Dict[str, np.ndarray], vacuum_min: float = 5.0, kinds=None, smooth: float = 1.5):
    """Order ``groups`` (label -> atom indices) along the periodic stacking coordinate ``s`` (period L)
    and add vacuum gaps (atom-free intervals >= ``vacuum_min`` A). Material-material boundaries sit
    midway between the facing planes; a material-vacuum boundary sits on the outermost plane.

    A rough or graded interface interleaves the two layers' atoms along s; the ordering uses each
    atom's majority label within +-``smooth`` A, so stray interface atoms do not break a layer (the
    charge bookkeeping is by position, so they are still counted where they are). Raises ValueError
    when a group is still not one contiguous layer."""
    s = np.mod(np.asarray(s, float), L)
    labels = list(groups)
    owner = np.full(len(s), -1)
    for g, lab in enumerate(labels):
        owner[np.asarray(groups[lab], int)] = g
    if np.any(owner < 0):
        raise ValueError("every atom must belong to a group")
    o = np.argsort(s)
    so, go = s[o], owner[o]
    N = len(so)
    if smooth > 0 and len(labels) > 1:
        ext = np.concatenate([so - L, so, so + L])
        gext = np.concatenate([go, go, go])
        sm = go.copy()
        for k in range(N):
            a, b = np.searchsorted(ext, [so[k] - smooth, so[k] + smooth], side="left")
            w = gext[a:b]
            vals, cnt = np.unique(w, return_counts=True)
            if cnt.max() > np.sum(w == go[k]):
                sm[k] = vals[np.argmax(cnt)]
        go = sm
    gap_after = np.diff(np.concatenate([so, [so[0] + L]]))      # gap from atom k to atom k+1 (cyclic)
    runs = []                                                   # [group, first s, last s]
    for k in range(N):
        if runs and go[k] == runs[-1][0] and gap_after[k - 1] < vacuum_min:
            runs[-1][2] = so[k]
        else:
            runs.append([go[k], so[k], so[k]])
    if len(runs) > 1 and runs[0][0] == runs[-1][0] and gap_after[N - 1] < vacuum_min:
        runs[0][1] = runs[-1][1] - L                            # the layer straddles s = 0
        runs.pop()
    seen = {}
    for g, *_ in runs:
        seen[g] = seen.get(g, 0) + 1
    bad = [labels[g] for g, c in seen.items() if c > 1]
    if bad:
        raise ValueError(f"groups are not layered along the stacking axis: {bad}")
    n = len(runs)
    start, end, vac_after = [0.0] * n, [0.0] * n, [None] * n
    for i in range(n):
        last = runs[i][2]
        nxt = runs[(i + 1) % n][1] + (L if i + 1 >= n else 0.0)
        while nxt <= last:
            nxt += L
        if nxt - last >= vacuum_min:
            # boundaries a hair outside the outermost planes: a plane exactly on a boundary would wrap to
            # the other end of the cell under floating-point rounding
            end[i], nstart = last + 1e-6, nxt - 1e-6
            vac_after[i] = (last + 1e-6, nxt - 1e-6)
        else:
            end[i] = nstart = 0.5 * (last + nxt)
        if i + 1 < n:
            start[i + 1] = nstart
        else:
            start[0] = nstart - L
    out = []
    for i in range(n):
        lab = labels[runs[i][0]]
        out.append(Region(lab, start[i], end[i], np.asarray(groups[lab], int), kind=(kinds or {}).get(lab, "gapped")))
        if vac_after[i] is not None:
            out.append(Region("vacuum", vac_after[i][0], vac_after[i][1], vacuum=True, kind="vacuum"))
    return out


# ----------------------------------------------------------------------------
# spectra and charges
# ----------------------------------------------------------------------------
def atom_weights(hr, atom_of_orb, natoms, kpts, U_orb=None, device="numpy"):
    """Eigenvalues [nk, nw] and atom weights [nk, nw, natoms] of H(k) (+ diag U_orb)."""
    nw = hr.num_wann
    G = np.zeros((nw, natoms))
    G[np.arange(nw), np.asarray(atom_of_orb)] = 1.0
    Es, Ps = [], []
    if device != "numpy":
        import torch
        dev = torch.device(device)
        Gt = torch.from_numpy(G).to(dev)
    for k in kpts:
        H = hr.Hk(k).toarray()
        if U_orb is not None:
            H[np.diag_indices(nw)] += U_orb
        if device != "numpy":
            w, v = torch.linalg.eigh(torch.from_numpy(H).to(dev))
            Es.append(w.cpu().numpy())
            Ps.append(((v.abs() ** 2).T @ Gt).cpu().numpy())
        else:
            w, v = np.linalg.eigh(H)
            Es.append(w)
            Ps.append((np.abs(v) ** 2).T @ G)
    return np.array(Es), np.array(Ps)


def _fd(E, mu, kT):
    if kT <= 0:
        return (E < mu).astype(float)
    return 1.0 / (1.0 + np.exp(np.clip((E - mu) / kT, -60, 60)))


def chemical_potential(Es, n_el, kT=0.0):
    """mu with sum_k sum_n f / nk = n_el; T = 0: midpoint of the last filled and first empty level."""
    nk = Es.shape[0]
    allE = np.sort(Es.ravel())
    if kT <= 0:
        nf = int(round(n_el * nk))
        return 0.5 * (allE[nf - 1] + allE[min(nf, len(allE) - 1)])
    lo, hi = allE[0] - 10 * kT, allE[-1] + 10 * kT
    for _ in range(200):
        mu = 0.5 * (lo + hi)
        if _fd(Es, mu, kT).sum() / nk > n_el:
            hi = mu
        else:
            lo = mu
    return 0.5 * (lo + hi)


def electron_counts(Es, Ps, mu, kT=0.0):
    return np.einsum("kn,kna->a", _fd(Es, mu, kT), Ps) / Es.shape[0]


def zval_of(symbols, zval=None):
    from .neutrality import ZVAL
    table = dict(ZVAL)
    table.update(zval or {})
    missing = sorted({s for s in symbols if s not in table})
    if missing:
        raise KeyError(f"no valence charge for {missing}; pass zval={{...}}")
    return np.array([table[s] for s in symbols], float)


def formal_charges(symbols, regions: List[Region], natoms: int, minor_frac: float = 0.1):
    """Formal oxidation state of every atom from its layer's MAJORITY composition (pymatgen's most probable
    charge-balanced assignment). Passivating H, species below ``minor_frac`` of a layer's heavy atoms
    (foreign atoms merged in at an interface), elemental layers, metals and vacuum carry 0.

    A layer whose majority composition has no charge-balanced assignment (an interface-graded layer such
    as Si with >10% O) has no well-defined formal polarization; its atoms are returned in ``undefined``
    so the caller can use the model's own charges there (inventing oxidation states would charge every
    plane and ramp the cumulative charge through the layer). Returns (q, undefined_atoms, labels)."""
    from collections import Counter
    from pymatgen.core import Composition
    sym = np.asarray(symbols)
    q = np.zeros(natoms)
    undefined, labels = [], []
    for r in regions:
        if r.vacuum or not len(r.atoms) or r.kind == "metal":
            continue
        heavy = [a for a in r.atoms if sym[a] != "H"]
        if not heavy:
            continue
        cnt = Counter(sym[heavy])
        major = {el: n for el, n in cnt.items() if n >= minor_frac * len(heavy)} or dict(cnt)
        if len(major) == 1:                                     # elemental layer
            continue
        try:
            guesses = Composition(major).oxi_state_guesses(max_sites=-50)
        except Exception:                                        # noqa: BLE001
            guesses = []
        if guesses:
            for a in heavy:
                if sym[a] in major:
                    q[a] = float(guesses[0].get(sym[a], 0.0))
        else:
            undefined.extend(int(a) for a in r.atoms)
            labels.append(r.label)
    return q, np.array(undefined, int), labels


# ----------------------------------------------------------------------------
# bound sheets
# ----------------------------------------------------------------------------
@dataclass
class Sheet:
    """Bound charge between two consecutive regions (sigma in C/m^2 and in e per cell)."""
    left: str
    right: str
    z: float
    sigma: float
    sigma_e: float
    uncertainty: float
    significant: bool = True
    via: tuple = ()                     # metal layers between the two (the sheet sits in the metal)
    kind: str = "bound"                 # "bound" | "space_charge" (next to a layer whose band crosses E_F)

    def as_dict(self):
        return dict(left=self.left, right=self.right, via=list(self.via), z=round(self.z, 3), kind=self.kind,
                    sigma_C_m2=round(self.sigma, 5), sigma_e_per_cell=round(self.sigma_e, 5),
                    uncertainty_C_m2=round(self.uncertainty, 5), significant=self.significant)


def _step_mean(s_sorted, cum, a, b):
    """Exact mean over [a, b] of the step function Q(s) = cum[#atoms with s_i <= s]."""
    inside = (s_sorted > a) & (s_sorted < b)
    edges = np.concatenate([[a], s_sorted[inside], [b]])
    vals = cum[np.searchsorted(s_sorted, edges[:-1], side="right")]
    return float(np.sum(vals * np.diff(edges)) / (b - a))


def region_mean(s, q, L, region: Region, margin=3.0):
    """Period average of the cumulative charge (e per cell, origin at the region start) and an
    uncertainty (spread over window placements; ~0 for a crystalline layer, the random dipole
    scale for an amorphous one)."""
    rel = np.mod(np.asarray(s, float) - region.lo, L)
    o = np.argsort(rel)
    zs = np.concatenate([rel[o] - L, rel[o], rel[o] + L])
    qs = np.concatenate([np.asarray(q, float)[o]] * 3)
    cum = np.concatenate([[0.0], np.cumsum(qs)]) - np.sum(np.asarray(q, float)[o])   # Q(0) = 0 at the start
    Lr = region.hi - region.lo
    if region.vacuum:
        lo, hi = 0.25 * Lr, 0.75 * Lr
        return _step_mean(zs, cum, lo, hi), 0.0
    m = min(margin, 0.3 * Lr)
    lo, hi = m, Lr - m
    p = region.period
    if p and hi - lo < p <= Lr:
        lo, hi = 0.5 * (Lr - p), 0.5 * (Lr + p)            # thin layer: one period, centred in it
    if p and hi - lo >= p - 1e-9:
        n = int(np.floor((hi - lo) / p + 1e-9))
        c = 0.5 * (lo + hi)
        vals = []
        for sh in np.linspace(-0.5, 0.5, 5) * (hi - lo - n * p):
            vals.append(_step_mean(zs, cum, c + sh - 0.5 * n * p, c + sh + 0.5 * n * p))
        return float(np.mean(vals)), float(np.std(vals))
    # no period (amorphous, or too thin): the period average is ill-defined at the scale of the layer's
    # random dipole. Estimate that scale from NON-overlapping ~3 A blocks (overlapping windows agree with
    # each other whatever the layer is, and would call a random offset significant)
    if hi - lo < 1.0:
        return _step_mean(zs, cum, 0.0, Lr), float("inf")
    mean = _step_mean(zs, cum, lo, hi)
    nb = max(2, int((hi - lo) // 3.0))
    edges = np.linspace(lo, hi, nb + 1)
    blocks = [_step_mean(zs, cum, edges[k], edges[k + 1]) for k in range(nb)]
    # RMS of Q(z) about its mean inside the window: where the charge distribution is cut moves the
    # average by up to this much, however flat the block means happen to be
    sq = _step_mean(zs, (cum - mean) ** 2, lo, hi)
    return float(mean), float(max(np.std(blocks) * np.sqrt(nb / max(nb - 1, 1)), np.sqrt(max(sq, 0.0))))


def bound_sheets(s, q, A, L, regions: List[Region], margin=3.0, sigma_min=2e-3, n_sigma=3.0):
    """Bound sheets between consecutive non-metal regions: sigma = Qbar(next) - Qbar(this), at their
    boundary. A metal is an equipotential reservoir with no polarization: the regions on either side
    of a metal (block) are joined by ONE sheet in the metal carrying the net charge enclosed between
    their interiors (its screening charge and the interface dipoles it forms cancel out).
    ``significant`` when |sigma| > max(sigma_min, n_sigma x uncertainty) (C/m^2)."""
    base = regions[0].lo
    qbar, unc = [], []
    for r in regions:
        if r.kind == "metal":
            qbar.append(float("nan"))
            unc.append(0.0)
            continue
        m, u = region_mean(s, q, L, r, margin)
        rel = np.mod(np.asarray(s) - base, L)
        start = np.mod(r.lo - base, L)
        before = float(np.sum(np.asarray(q)[rel < start - 1e-9])) if start > 1e-9 else 0.0
        qbar.append(m + before)
        unc.append(u)
    conv = E_PER_A2 / A
    total = float(np.sum(q))
    n = len(regions)
    nonmetal = [i for i, r in enumerate(regions) if r.kind != "metal"]
    out = []
    for a_i, i in enumerate(nonmetal):
        j = nonmetal[(a_i + 1) % len(nonmetal)]
        between, k = [], (i + 1) % n
        while k != j:
            between.append(k)
            k = (k + 1) % n
        sig_e = qbar[j] - qbar[i] - (total if j <= i else 0.0)
        if between:
            z = float(np.mod(0.5 * (regions[between[0]].lo + regions[between[0]].lo
                                    + np.mod(regions[between[-1]].hi - regions[between[0]].lo, L)), L))
        else:
            z = float(np.mod(regions[i].hi, L))
        u = float(np.hypot(unc[i], unc[j])) * conv
        sig = sig_e * conv
        out.append(Sheet(regions[i].label, regions[j].label, z, sig, sig_e, u,
                         bool(abs(sig) > max(sigma_min, n_sigma * u)), tuple(regions[b].label for b in between)))
    return out, np.array(qbar), np.array(unc)


# ----------------------------------------------------------------------------
# Poisson
# ----------------------------------------------------------------------------
def poisson_1d(zg, L, A, sheets=(), charges=None, z_charges=None, eps=None, bc="periodic", z_vac=None):
    """Electron potential energy U(z) (eV, mean zero) on the uniform grid ``zg`` (one period L).

    sheets    : [(z, sigma C/m^2)]
    charges   : point charges per cell (e) at z_charges (deposited on the nearest grid point)
    eps       : relative permittivity on the grid (default 1: bare)
    bc        : "periodic" (the potential closes over the period) or "isolated" (field-free at z_vac)
    """
    dz = zg[1] - zg[0]
    n = len(zg)
    rho = np.zeros(n)
    for z, sg in sheets:
        rho[int(np.round(((z - zg[0]) % L) / dz)) % n] += sg
    if charges is not None:
        idx = np.round(((np.asarray(z_charges) - zg[0]) % L) / dz).astype(int) % n
        np.add.at(rho, idx, np.asarray(charges, float) * E_PER_A2 / A)
    eps = np.ones(n) if eps is None else np.broadcast_to(eps, (n,))
    C = np.cumsum(rho)
    inv = 1.0 / eps
    if bc == "periodic":
        D0 = -np.sum(C * inv) / np.sum(inv)
    else:
        D0 = -C[int(np.argmin(np.abs(((zg - z_vac + 0.5 * L) % L) - 0.5 * L)))]
    E = (D0 + C) / (EPS0 * eps)
    U = np.cumsum(E) * dz * 1e-10                 # electron potential energy U = -phi (eV)
    return U - U.mean(), E


def _interp_periodic(zg, U, L, z):
    zz = zg[0] + np.mod(np.asarray(z) - zg[0], L)
    return np.interp(zz, np.concatenate([zg, [zg[0] + L]]), np.concatenate([U, [U[0]]]))


# ----------------------------------------------------------------------------
# result + driver
# ----------------------------------------------------------------------------
@dataclass
class PolarResult:
    """Outcome of :func:`planar_field`."""
    hr: object
    regions: List[Region]
    sheets: List[Sheet]
    applied: bool
    mode: str
    zg: np.ndarray
    U: np.ndarray                       # added electron potential energy on the grid (eV)
    U_atom: np.ndarray                  # ... at each atom (eV)
    dq: np.ndarray                      # induced charge per atom (e), self-consistent mode
    q0: np.ndarray                      # zero-field Loewdin charge per atom (e)
    mu: float
    gap0: float
    converged: bool
    n_iter: int
    bare_drop: Dict[str, float]         # drop across each region from the bound sheets alone, eps = 1 (eV)
    drop: Dict[str, float]              # final drop across each region (eV)
    moved_charge: float                 # |charge| moved between regions (e per cell)
    flags: list
    spectrum: Optional[tuple] = None    # (Es, Ps) of the final Hamiltonian on the k-mesh
    interior_field: Dict[str, float] = field(default_factory=dict)   # mean field inside each layer, away
                                                                       # from its interfaces (V/A, robust)

    def report(self):
        return dict(applied=self.applied, mode=self.mode, converged=self.converged, n_iter=self.n_iter,
                    gap0=round(self.gap0, 4), mu=round(self.mu, 4), moved_charge_e_per_cell=round(self.moved_charge, 5),
                    regions=[r.as_dict() for r in self.regions], sheets=[s.as_dict() for s in self.sheets],
                    bare_drop_eV={k: round(v, 4) for k, v in self.bare_drop.items()},
                    drop_eV={k: round(v, 4) for k, v in self.drop.items()},
                    interior_field_V_per_A={k: round(v, 5) for k, v in self.interior_field.items()},
                    flags=self.flags)


def _self_consistent(hr, aoo, natoms, kpts, s, L, A, zg, sheets, n_el, n0, bc, z_vac, kT, kT_pre, beta, hist,
                     tol, maxiter, device, verbose, dq_init=None, precondition=True, span_cap=None, patience=30):
    """TB-Hartree self-consistency: bound sheets + induced charges in a bare Poisson equation.

    Pulay mixing on the induced atomic charges with the residual preconditioned by the linearised
    metallic response, (I - D_p K)^-1 R (D_p: DOS at mu per atom with mu floating; K: bare 1D sheet
    Green's function). Without it a metallised slab sloshes charge between its faces.

    Stops early, unconverged, when the potential spans more than ``span_cap`` eV (diverging: screening only ever
    shrinks the bare field) or the residual has not fallen by 10% for ``patience`` iterations (stalled).
    Returns (U, dq, mu, converged, n_iter, (Es, Ps), status)."""
    nat = natoms
    dq = np.zeros(nat) if dq_init is None else np.asarray(dq_init, float).copy()
    C = QE * 1e-10 / (2 * EPS0 * A * 1e-20)                 # eV per (e/cell) per A
    d = np.abs(s[:, None] - s[None, :])
    if bc == "periodic":
        d = np.mod(d, L)
        K = C * (d - d ** 2 / L)
    else:
        K = C * d
    X, F = [], []
    conv, it, status = False, 0, f"not converged in {maxiter} iterations"
    best, stall = np.inf, 0
    for it in range(maxiter):
        U, _ = poisson_1d(zg, L, A, sheets, dq, s, bc=bc, z_vac=z_vac)
        Ua = _interp_periodic(zg, U, L, s)
        Es, Ps = atom_weights(hr, aoo, nat, kpts, U_orb=Ua[aoo], device=device)
        mu = chemical_potential(Es, n_el, kT)
        dq_out = -(electron_counts(Es, Ps, mu, kT) - n0)
        res = dq_out - dq
        err = float(np.abs(res).max())
        span = float(Ua.max() - Ua.min())
        if verbose:
            print(f"    polar SC it {it:3d}  max|d(dq)| {err:.2e} e  mu {mu:+.3f}  span {span:.3f} eV", flush=True)
        if err < tol:
            conv, status = True, "converged"
            dq = dq_out
            break
        if span_cap is not None and span > span_cap:
            status = f"diverged: the potential spans {span:.0f} eV, more than {span_cap:.0f} eV"
            break
        if err < 0.9 * best:
            best, stall = err, 0
        else:
            stall += 1
            if stall >= patience:
                status = f"stalled: residual {err:.2e} e, not below {0.9 * best:.2e} e for {patience} iterations"
                break
        if precondition and kT > 0:
            f = _fd(Es, mu, kT_pre)
            Dl = np.einsum("kn,kna->a", f * (1 - f) / kT_pre, Ps) / len(Es)
            if Dl.sum() > 1e-8:
                Dp = np.diag(Dl) - np.outer(Dl, Dl) / Dl.sum()
                res = np.linalg.solve(np.eye(nat) - Dp @ K, res)
        X.append(dq.copy()); F.append(res.copy())
        X, F = X[-hist:], F[-hist:]
        if len(F) > 1:
            dF = np.array([F[i + 1] - F[i] for i in range(len(F) - 1)]).T
            dX = np.array([X[i + 1] - X[i] for i in range(len(X) - 1)]).T
            g, *_ = np.linalg.lstsq(dF, res, rcond=None)
            dq = dq + beta * res - (dX + beta * dF) @ g
        else:
            dq = dq + beta * res
    U, _ = poisson_1d(zg, L, A, sheets, dq, s, bc=bc, z_vac=z_vac)
    return U, dq, mu, conv, it + 1, (Es, Ps), status


def planar_field(hr, atoms, regions: List[Region], kpts, axis: int = 2, zval=None, mode: str = "self_consistent",
                 sheets: str = "significant", margin: float = 3.0, sigma_min: float = 2e-3, n_sigma: float = 3.0,
                 kT: float = 0.15, kT_pre: float = 0.3, beta: float = 0.5, hist: int = 10, tol: float = 2e-4,
                 maxiter: int = 300, dz: float = 0.05, device: str = "numpy", verbose: bool = False,
                 atom_of_orb=None, space_charge: bool = True, eps_estimate: Optional[float] = None,
                 metal_dos: float = 0.02, bound_charge="formal") -> PolarResult:
    """Long-range field of a planar stack (see the module docstring).

    hr, atoms : the ZERO-FIELD model (raw, or a :class:`~tailwater.lineup.LineupResult`'s aligned ``hr``)
    regions   : :class:`Region` list covering one period along the stacking axis (:func:`planar_regions`)
    mode      : "self_consistent" (default: TB-Hartree with the model's own screening; captures
                compensation/metallisation) or "sheets_only" (bound sheets, charges and field reported,
                nothing applied)
    sheets    : "significant" (apply sheets above ``max(sigma_min, n_sigma x uncertainty)`` — crystalline
                polarization jumps; the random dipole of an amorphous layer stays out) or "all"
    space_charge : apply sheets next to a layer whose own bands cross the zero-field Fermi level (charge
                the zero-field model already put across that layer's gap: band bending of a charged layer).
                False: only bound (polarization) sheets are applied; the others are reported
    eps_estimate : dielectric constant used only to choose the starting point (compensated or not)
    bound_charge : "formal" (default) — formal oxidation states of each layer's composition on the actual
                geometry: the ionic-limit polarization, independent of the model's eigenvectors, and closer
                to DFT than V4's own charges on every wurtzite tested (GaN/AlN sheet 0.048 vs DFT 0.028 C/m^2,
                V4 charges 0.138); it has no electronic (covalency, stacking) contribution, so polytypes of one
                compound get no sheet. When a layer has no charge-balanced formal assignment (a graded or
                off-stoichiometric layer), the model's charges are used for every layer (flag
                ``formal_charge_undefined``). "model" — the zero-field model's own Loewdin charges (equal to the
                model's Berry-phase polarization by the surface theorem). An array: per-atom bound charges (e)
                supplied by the caller, e.g. the RAW model's charges when the field is solved on a re-aligned H
    metal_dos : states/eV per cell at the Fermi level above which a formerly gapped layer is reported
                as metallised by the field (flag ``metallized``)

    A self-consistent field that does not converge (diverging, stalled, or out of iterations) is not applied:
    the zero-field model is returned with the flag ``polar_not_converged``.
    """
    from .lineup import orbital_atom_map, _shifted_hr
    nrm, A, L = stacking_frame(atoms.cell, axis)
    s = np.mod(atoms.positions @ nrm, L)
    aoo = orbital_atom_map(hr, atoms) if atom_of_orb is None else np.asarray(atom_of_orb)
    Z = zval_of(atoms.get_chemical_symbols(), zval)
    n_el = float(Z.sum())
    nat = len(atoms)
    flags = []
    # zero-field charges
    Es0, Ps0 = atom_weights(hr, aoo, nat, kpts, device=device)
    mu0 = chemical_potential(Es0, n_el, 0.0)
    n0 = electron_counts(Es0, Ps0, mu0, 0.0)
    nocc = np.sum(Es0 < mu0, axis=1)
    gap0 = float(Es0[np.arange(len(Es0)), np.minimum(nocc, Es0.shape[1] - 1)].min()
                 - Es0[np.arange(len(Es0)), np.maximum(nocc - 1, 0)].max())
    q0 = Z - n0
    qb = q0
    if not isinstance(bound_charge, str):
        # per-atom bound charges given by the caller (e): e.g. the zero-field charges of the RAW model while the field
        # is solved on a re-aligned H (Stage 3b: q0 = planar_field(raw, mode="sheets_only").q0)
        qb = np.asarray(bound_charge, dtype=float).reshape(-1)
        if len(qb) != nat:
            raise ValueError(f"bound_charge has {len(qb)} entries for {nat} atoms")
    elif bound_charge == "formal":
        qf, undef, unbal = formal_charges(atoms.get_chemical_symbols(), regions, nat)
        if len(undef):
            # one charge model for the whole stack. A layer on the model's charges next to a formal one (neutral by
            # construction) would carry the charge transferred across their interface on its side only, and the
            # sheet bookkeeping turns that into a bound charge (Si film with interface O | SiO2: -3.8 e/cell)
            flags.append(dict(flag="formal_charge_undefined", regions=unbal,
                              note="no charge-balanced oxidation states for these layers' majority compositions "
                                   "(graded or off-stoichiometric): the model's own charges are used for every "
                                   "layer, since mixing them with formal charges would count the charge "
                                   "transferred at an interface on one side only"))
        else:
            qb = qf
    # classify layers from the zero-field DOS at E_F on their interior atoms (away from interfaces, where
    # metal-induced gap states live): a gapped layer with no gap around E_F is a metal (a reservoir); one
    # whose gap lies beside E_F carries space charge
    ft = _fd(Es0, mu0, 0.05)
    Dz = np.einsum("kn,kna->a", ft * (1 - ft) / 0.05, Ps0) / len(Es0)
    charged = set()
    for r in regions:
        if r.vacuum or not len(r.atoms):
            continue
        rel = np.mod(s[r.atoms] - r.lo, L)
        Lr = r.hi - r.lo
        inner = r.atoms[(rel > min(margin, 0.3 * Lr)) & (rel < Lr - min(margin, 0.3 * Lr))]
        inner = inner if len(inner) else r.atoms
        if float(Dz[inner].mean()) <= metal_dos:
            continue
        if r.kind == "metal":
            continue
        w = Ps0[:, :, inner].sum(-1)
        E = np.sort(Es0[(w >= 0.3 * min(1.0, 3.0 * len(inner) / nat)) & (np.abs(Es0 - mu0) < 2.0)])
        has_gap = len(E) > 1 and np.max(np.diff(E)) > 0.3
        if has_gap:
            charged.add(r.label)
        else:
            r.kind = "metal"
    for r in regions:                                   # periods from the zero-field plane charges of the interior
        if not r.vacuum and r.period is None and len(r.atoms) >= 4:
            rel = np.mod(s - r.lo, L)
            Lr = r.hi - r.lo
            m = min(margin, 0.3 * Lr)
            inner = np.where((rel > m) & (rel < Lr - m))[0]
            if len(inner) >= 4:
                r.period = plane_period(s[inner], qb[inner])
            if r.period is None:
                # a thin crystalline layer shows too few interior planes for its charge period (and model
                # charges vary near interfaces): take the structural period of the whole layer, i.e. plane
                # spacings and plane compositions repeating. An amorphous layer has none.
                r.period = plane_period(rel[r.atoms], atoms.numbers[r.atoms].astype(float), qabs=0.5)
    shs, qbar, unc = bound_sheets(s, qb, A, L, regions, margin, sigma_min, n_sigma)
    if sheets == "all":
        for x in shs:
            x.significant = True
    held = []
    for x in shs:
        if x.left in charged or x.right in charged:
            x.kind = "space_charge"
            if not space_charge and x.significant:
                x.significant = False
                held.append(dict(sheet=f"{x.left}|{x.right}", sigma=round(x.sigma, 5)))
    if held:
        flags.append(dict(flag="space_charge_not_applied", sheets=held,
                          note="a neighbouring layer's bands cross the zero-field Fermi level; its charge would "
                               "bend bands (space_charge=True applies it)"))
    use = [(x.z, x.sigma) for x in shs if x.significant]
    ng = int(round(L / dz))
    zg = regions[0].lo + np.arange(ng) * (L / ng)
    vac = [r for r in regions if r.vacuum]
    bc = "isolated" if vac else "periodic"
    z_vac = float(np.mod(0.5 * (max(vac, key=lambda r: r.hi - r.lo).lo + max(vac, key=lambda r: r.hi - r.lo).hi), L)) if vac else None

    def interior_fields(U):
        """Mean field (V/A) inside each layer, over its interior window (away from interfaces, where the
        compensating charge and the interface dipoles sit)."""
        out = {}
        for r in regions:
            if r.vacuum:
                continue
            Lr = r.hi - r.lo
            m = min(margin, 0.3 * Lr)
            a, b = r.lo + m, r.hi - m
            if b - a < 1.0:
                continue
            out[r.label] = float((_interp_periodic(zg, U, L, b) - _interp_periodic(zg, U, L, a)) / (b - a))
        return out

    def drops(U):
        out = {}
        for r in regions:
            if r.vacuum:
                continue
            out[r.label] = float(_interp_periodic(zg, U, L, r.lo + 0.01) - _interp_periodic(zg, U, L, r.hi - 0.01))
        return out

    Ub, _ = poisson_1d(zg, L, A, use, bc=bc, z_vac=z_vac)
    bare = drops(Ub)
    noisy = [dict(sheet=f"{x.left}|{x.right}", sigma=round(x.sigma, 5), uncertainty=round(x.uncertainty, 5))
             for x in shs if not x.significant and x.kind == "bound" and abs(x.sigma) > sigma_min]
    if noisy:
        flags.append(dict(flag="sheets_below_noise", sheets=noisy,
                          note=f"{len(noisy)} sheet(s) within the uncertainty of their layers' averages (no plane "
                               "period: amorphous or thin layers); not applied (polar_sheets='all' applies them)"))
    if not use:
        U = np.zeros_like(zg)
        return PolarResult(hr, regions, shs, False, mode, zg, U, np.zeros(nat), np.zeros(nat), q0, float(mu0), gap0,
                           True, 0, bare, drops(U), 0.0, flags, (Es0, Ps0))
    eps_guess = float(eps_estimate) if eps_estimate else 4.0
    screened = max(abs(v) for v in bare.values()) / eps_guess
    if mode != "self_consistent":
        return PolarResult(hr, regions, shs, False, mode, zg, Ub, _interp_periodic(zg, Ub, L, s), np.zeros(nat), q0,
                           float(mu0), gap0, True, 0, bare, bare, 0.0, flags, (Es0, Ps0))
    # starting guess: each significant sheet compensated on its own plane when the bound charges alone
    # would close the gap (the metallised state is far from zero field); otherwise start from zero
    dq0 = None
    if screened > gap0:
        dq0 = np.zeros(nat)
        per = E_PER_A2 / A
        for z, sg in use:
            dd = np.abs(np.mod(s - z + 0.5 * L, L) - 0.5 * L)
            near = np.where(dd < dd.min() + 0.3)[0]
            dq0[near] -= 0.97 * sg / per / len(near)
    # screening only ever shrinks the bare field: a potential much wider than it means the iteration is diverging
    span_cap = max(3.0 * float(Ub.max() - Ub.min()), 20.0)
    U, dq, mu, conv, nit, spec, status = _self_consistent(hr, aoo, nat, kpts, s, L, A, zg, use, n_el, n0, bc, z_vac,
                                                          kT, kT_pre, beta, hist, tol, maxiter, device, verbose,
                                                          dq_init=dq0, span_cap=span_cap)
    if not conv:
        flags.append(dict(flag="polar_not_converged", iterations=nit, status=status,
                          note=f"self-consistent field {status}: NOT applied, the zero-field model is returned "
                               "(the bound sheets are reported)"))
        return PolarResult(hr, regions, shs, False, mode, zg, Ub, _interp_periodic(zg, Ub, L, s), np.zeros(nat), q0,
                           float(mu0), gap0, False, nit, bare, bare, 0.0, flags, (Es0, Ps0))
    Es, Ps = spec
    f = _fd(Es, mu, max(kT, 1e-3))
    Dat = np.einsum("kn,kna->a", f * (1 - f) / max(kT, 1e-3), Ps) / len(Es)
    f0 = _fd(Es0, mu0, max(kT, 1e-3))
    D0 = np.einsum("kn,kna->a", f0 * (1 - f0) / max(kT, 1e-3), Ps0) / len(Es0)
    met = {}
    for r in regions:
        if r.vacuum or r.kind == "metal" or not len(r.atoms):
            continue
        d1, d0 = float(Dat[r.atoms].sum()), float(D0[r.atoms].sum())
        if d1 > metal_dos and d1 > 3 * d0:
            met[r.label] = round(d1, 4)
    if met:
        flags.append(dict(flag="metallized", regions=met,
                          note="the polar field closes the gap: charge crosses it (metallised polar surface / "
                               "2D carrier gas); states/eV per cell at E_F given per layer"))
    Ua = _interp_periodic(zg, U, L, s)
    o = np.argsort(np.mod(s - zg[0], L))
    cum = np.cumsum(dq[o])
    moved = float(cum.max() - min(0.0, cum.min())) if len(cum) else 0.0      # charge carried across a plane
    hr_out = _shifted_hr(hr, Ua[aoo])
    return PolarResult(hr_out, regions, shs, True, mode, zg, U, Ua, dq, q0, float(mu), gap0, conv, nit, bare, drops(U),
                       moved, flags, spec, interior_fields(U))


# ----------------------------------------------------------------------------
# bulk polarization (Berry phase)
# ----------------------------------------------------------------------------
def bulk_polarization(hr, atoms, axis: int = 2, zval=None, n_occ=None, n_string: int = 24, n_perp: int = 8):
    """King-Smith-Vanderbilt formal polarization of a bulk cell along lattice vector ``axis``.

    Convention-1 H(k) (orbital positions in the Bloch phase), periodic-gauge closure, strings along
    b_axis on an ``n_perp x n_perp`` grid, all strings put on one branch before averaging. The ionic
    part uses the valence charges ``zval`` (default: the model's pseudopotential valences). Returns
    ``P`` (C/m^2 along the normal of the other two lattice vectors) reduced to [0, quantum), the
    quantum ``e R / Omega``, the fraction ``P/quantum`` and the string spread (rad; small = well
    converged / insulating). Only differences on one branch, or values against a symmetry-fixed
    reference, are physical."""
    cell = np.asarray(atoms.cell, float)
    nrm, A, L = stacking_frame(cell, axis)
    Z = zval_of(atoms.get_chemical_symbols(), zval)
    nocc = int(round(Z.sum())) if n_occ is None else int(n_occ)
    pos = np.asarray(hr.positions, float)
    tau = pos @ np.linalg.inv(cell)
    nw = hr.num_wann
    Rs = np.asarray(hr.Rs, float)
    per = [x for x in (0, 1, 2) if x != axis]
    g = np.arange(n_perp) / n_perp
    phases = []
    Lam = np.exp(2j * np.pi * tau[:, axis])
    for i1 in g:
        for i2 in g:
            ks = np.zeros((n_string, 3))
            ks[:, axis] = np.arange(n_string) / n_string
            ks[:, per[0]] = i1
            ks[:, per[1]] = i2
            U = []
            for k in ks:
                ph = np.exp(2j * np.pi * (Rs @ k + tau[hr.cols] @ k - tau[hr.rows] @ k)) * hr.vals
                H = np.zeros((nw, nw), complex)
                np.add.at(H, (hr.rows, hr.cols), ph)
                H = H + H.conj().T + np.diag(np.asarray(hr.on_site, float))
                U.append(np.linalg.eigh(H)[1][:, :nocc])
            U.append(np.conj(Lam)[:, None] * U[0])
            phi = 0.0
            for j in range(n_string):
                sgn, _ = np.linalg.slogdet(U[j].conj().T @ U[j + 1])
                phi += np.angle(sgn)
            phases.append(phi)
    ph = np.array(phases)
    al = ph[0] + (ph - ph[0] + np.pi) % (2 * np.pi) - np.pi
    s_el = -al.mean() / (2 * np.pi)                       # sum of occupied Wannier centres (fractional)
    frac_ion = np.asarray(atoms.get_scaled_positions(wrap=False))[:, axis]
    frac = float(np.mod(np.sum(Z * frac_ion) - s_el, 1.0))
    quantum = float(QE / (A * 1e-20))
    spread = float(np.std((ph - ph[0] + np.pi) % (2 * np.pi) - np.pi))
    return dict(P=frac * quantum, quantum=quantum, fraction=frac, string_spread=spread, n_occ=nocc)
