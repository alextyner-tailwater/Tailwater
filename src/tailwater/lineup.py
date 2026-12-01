"""Zero-field potential lineup: band alignment of heterostructures from a local Hamiltonian.

    from tailwater import ZeroFieldLineup
    res = ZeroFieldLineup(hr, atoms, reference="metal").run()
    res.hr                  # SparseHR with aligned on-site energies (drop-in for bands / DOS / NEGF)
    res.report()            # domains, interface steps, flat-band edges, validity flags
    res.plot_profile(); res.plot_map()

Physics
-------
A machine-learned tight-binding model such as Tailwater is *nearsighted*: every matrix
element is predicted from the atomic environment within a finite radius, and the energy
zero it learned is a per-structure convention of the training data (the valence-band
maximum of an insulator, the Fermi level of a metal). Inside a heterostructure the
atoms within a few angstrom of an interface are referenced *jointly* with the material
across it, but atoms further away relax back to their own material's convention. The
long-range part of the electrostatics — the macroscopic (G = 0) potential that carries
an interface dipole through a whole layer — cannot be represented.

In the **zero-field limit** (undoped, charge-neutral layers at flat band) that missing
part is simple and exact: the macroscopic potential is *piecewise constant*, flat inside
every domain and stepping only at interfaces, and each step is fixed by the charge
rearrangement within a few angstrom of its interface (Van de Walle & Martin, PRB 35,
8154 (1987); Baldereschi, Baroni & Resta, PRL 61, 734 (1988)). The step is therefore a
local property — exactly the part a local model can know — while its propagation through
the layers is trivial.

The lineup reconstructs that piecewise-constant potential:

1. **Domains** — chemically homogeneous regions (automatic, or user labels), classified
   metallic or gapped from their own spectrum (gauge-independent gap detection).
2. **Cells** — atoms binned by their distance to each neighbouring domain, so every
   geometry (slab, superlattice, wire, inclusion) is handled the same way; each cell
   carries a band reference (valence-band centroid by default) from its projected DOS.
3. **Local steps** — at every interface the model's own relative alignment of the two
   *anchor* cells (touching cells; one cell deeper on the insulator side of a metal
   contact, to step past metal-induced gap states) gives one equation between the two
   domain levels. Shifts are measured with the valence-band CENTROID: a rigid potential
   shift moves it one-to-one, while the weak gap-state tails next to an interface — which
   push a threshold band edge up by up to ~0.9 eV — barely move it. Metals are fixed at 0 (their model zero is E_F); with no metal, a
   reference domain keeps its own level.
4. **Levels** — the equations are solved by weighted least squares on the domain graph.
   A tree is solved exactly; a loop (periodic superlattice, several contacts) is
   over-determined and its residual is a built-in *transitivity* test of the locality
   assumption.
5. **Alignment** — every cell of a gapped domain is shifted onto its domain level
   (rigid on-site shifts), the system is re-diagonalised and re-measured, and the shifts
   are iterated until the reference is flat (hybridisation between shifted cells makes it
   a small fixed-point problem).

What it does NOT do: fields inside layers (doping, fixed charge, bias, depletion) — by
construction there are none; and it cannot be more accurate than the model's local
interface alignment, which the report exposes step by step. Layers thinner than about
twice the model's reach violate the independence of the steps and are flagged.

Screened charge-neutrality steps (``steps="neutrality"``)
--------------------------------------------------------
The model's own interface steps come out compressed (it places neighbouring materials
close to one energy zero). With ``steps="neutrality"`` every step is replaced, after the
alignment loop, by (:mod:`tailwater.neutrality`)

    VB_B - VB_A = N + S * D

* ``N`` — charge-neutrality (branch-point) alignment of the two layer interiors (Tersoff;
  Moench/Schleife branch point from the projected eigenstates, so amorphous layers work);
* ``D`` — the model's own branch-point mismatch in the interface zone, where it sees both
  materials on one energy zero; zone and interior groups are taken in each layer's
  stoichiometry, since the branch-point windows count states per atom;
* ``S`` — Moench's pinning factor ``1/(1 + 0.1 (eps - 1)^2)`` from the in-situ
  clamped-ion dielectric constants (tight-binding Kubo sum; harmonic mean of the two
  layers). At a metal contact the Fermi level is pinned at the insulator's neutrality
  level, screened by the insulator's ``S``.

Every quantity comes from the model's Hamiltonian. Benchmarks (V4): InterMat Table 2 (21
valence-band offsets) MAE 0.29 eV vs r2SCAN and 0.24 vs experiment, against 0.44/0.45 for
the default steps; the Si/SiO2/{Y2O3, a-Al2O3}/HfO2/Ru Fermi-level swing of Cao et al.
(2025) comes out +0.41 to +0.69 eV on stacks with 14-21 A of SiO2 or clean, fully bonded
interfaces (the paper's GGA supercells: +0.44 at the Si midgap; flat-band
experiments ~0.5). Limits: layers need an
interior (a single SiO2 period is not enough: seeds then scatter by +-0.7 eV), absolute
positions are less certain than differences (flag ``fermi_level_outside_gap``), gap states
from structural defects enter the neutrality levels, and the neutrality levels inherit the
model's conduction-band errors (Si, II-VI). ``steps={(a, b): VB_b - VB_a}`` imposes known
valence-band steps instead (DFT-anchored mode); ``Domain.vbm`` and
``LineupResult.vbm_offsets()`` report the aligned valence-band maxima.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = ["ZeroFieldLineup", "LineupResult", "Domain", "Interface", "LineupCell",
           "zero_field_lineup", "lineup_ensemble", "orbital_atom_map", "ANIONS", "METALLIC_ELEMENTS"]

#: elements treated as anions when grouping a compound into one domain
ANIONS = frozenset({"O", "N", "F", "S", "Se", "Te", "Cl", "Br", "I", "P", "As", "Sb"})

#: elements whose single-element domains are metals by default. A small metal particle or wire
#: sampled on a coarse k-mesh shows discrete, gap-like levels, so for elemental metals the
#: spectral gap test is not trusted; compounds (oxides, silicides, ...) are classified from
#: their own spectrum. Override with ``kinds=``.
METALLIC_ELEMENTS = frozenset("""Li Na K Rb Cs Be Mg Ca Sr Ba Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd
Ag Cd Hf Ta W Re Os Ir Pt Au Hg Al Ga In Tl Sn Pb La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu""".split())

#: a compound domain is gapped only if its spectrum has a gap whose valence top lies within this many eV of the
#: model's zero for it (the VBM convention, or ``gap_hint``); farther dips do not count
GAP_NEAR_ZERO = 1.5


def _is_ionic(symbols, fraction: float = 0.25) -> bool:
    """A compound whose valence band is its anions' band (O 2p, S 3p, ...): anions make up at least
    ``fraction`` of the heavy atoms. A few anions inside a covalent or metallic region (an O bridging a
    substrate Si-Si bond, a sub-oxide, an adsorbate) do not make it one — its band reference stays on
    the majority atoms."""
    heavy = [s for s in symbols if s != "H"]
    n_an = sum(1 for s in heavy if s in ANIONS)
    return n_an > 0 and n_an >= fraction * max(1, len(heavy))


# ---------------------------------------------------------------------------------------
# data containers
# ---------------------------------------------------------------------------------------
@dataclass
class Domain:
    index: int
    label: str
    atoms: np.ndarray
    formula: str
    kind: str = "gapped"                 # "metal" | "gapped"
    fixed: bool = False                  # level held fixed (reference)
    level: float = float("nan")          # aligned band reference (VB top by default), eV vs E_F / reference
    vb: float = float("nan")             # aligned valence-band top (interior cells), eV
    cb: float = float("nan")             # aligned conduction-band bottom (interior cells), eV
    max_depth: float = float("nan")      # largest distance of an atom to a neighbouring domain, A
    vbm: float = float("nan")            # aligned valence-band MAXIMUM of the interior (eigenstate readout; set by
                                         # steps="neutrality" or imposed steps), eV
    cbm: float = float("nan")            # aligned conduction-band MINIMUM of the interior (same readout), eV

    def as_dict(self):
        return dict(index=self.index, label=self.label, formula=self.formula, kind=self.kind,
                    n_atoms=int(len(self.atoms)), fixed=self.fixed, level=_f(self.level),
                    vb=_f(self.vb), cb=_f(self.cb), gap=_f(self.cb - self.vb), vbm=_f(self.vbm),
                    cbm=_f(self.cbm), max_depth=_f(self.max_depth))


@dataclass
class Interface:
    a: int
    b: int
    n_bonds: int
    atoms: np.ndarray = field(default_factory=lambda: np.zeros(0, int))   # atoms bonded across THIS interface
    center: Optional[np.ndarray] = None
    anchor_a: Optional[int] = None       # cell index used on side a (None: metal side)
    anchor_b: Optional[int] = None
    step: float = float("nan")           # level_b - level_a implied by the model's local alignment
    residual: float = float("nan")       # (solved level_b - level_a) - step
    weight: float = 1.0

    def as_dict(self, domains):
        return dict(domains=[domains[self.a].label, domains[self.b].label], n_bonds=self.n_bonds,
                    n_atoms=int(len(self.atoms)),
                    center=None if self.center is None else [round(float(x), 3) for x in self.center],
                    anchor_cells=[self.anchor_a, self.anchor_b], step=_f(self.step),
                    residual=_f(self.residual), weight=_f(self.weight))


@dataclass
class LineupCell:
    index: int
    domain: int
    facing: Optional[int]                # neighbouring domain across that interface (None: interior)
    bin: int                             # distance bin from that interface (0 = touching)
    atoms: np.ndarray
    proj_atoms: np.ndarray               # atoms whose projected DOS defines the band reference
    depth: float                         # mean distance to the facing domain, A
    iface: Optional[int] = None          # interface (index) it is binned against
    raw_vb: float = float("nan")
    raw_cb: float = float("nan")
    raw_ref: float = float("nan")
    vb: float = float("nan")
    cb: float = float("nan")
    ref: float = float("nan")
    shift: float = 0.0
    gap_weight: float = float("nan")     # weight inside the gap / valence weight (MIGS, defects)
    edge_tail: float = float("nan")      # valence weight within 0.3 eV of the edge / valence weight
    metallized: bool = False             # hybridised into a contacting metal: no band reference

    def as_dict(self, domains):
        return dict(index=self.index, domain=domains[self.domain].label,
                    facing=None if self.facing is None else domains[self.facing].label,
                    iface=self.iface, bin=self.bin, n_atoms=int(len(self.atoms)), n_proj=int(len(self.proj_atoms)),
                    depth=_f(self.depth), raw_vb=_f(self.raw_vb), raw_cb=_f(self.raw_cb),
                    raw_ref=_f(self.raw_ref), vb=_f(self.vb), cb=_f(self.cb), ref=_f(self.ref),
                    shift=_f(self.shift), gap_weight=_f(self.gap_weight), edge_tail=_f(self.edge_tail),
                    metallized=self.metallized)


def _f(x):
    return None if x is None or not np.isfinite(x) else float(x)


# ---------------------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------------------
def orbital_atom_map(hr, atoms, tol: float = 0.1) -> np.ndarray:
    """Atom index of every orbital, by minimum-image distance between the Wannier centres
    (``hr.positions``) and the atoms. Correct for the API's output, where every orbital sits
    on its atom (the server may wrap positions into the cell — handled)."""
    if getattr(hr, "positions", None) is None:
        raise ValueError("the Hamiltonian carries no orbital positions; cannot map orbitals to atoms")
    op = np.asarray(hr.positions, float)
    P = atoms.get_positions()
    cell = np.asarray(atoms.cell.array if hasattr(atoms.cell, "array") else atoms.cell, float)
    pbc = np.asarray(atoms.pbc, bool)
    inv = np.linalg.inv(cell) if abs(np.linalg.det(cell)) > 1e-8 else None
    out = np.empty(len(op), int)
    worst = 0.0
    for s in range(0, len(op), 512):
        d = op[s:s + 512, None, :] - P[None, :, :]
        if inv is not None:
            fr = d @ inv
            fr[..., pbc] -= np.round(fr[..., pbc])
            d = fr @ cell
        r = np.linalg.norm(d, axis=2)
        j = r.argmin(1)
        out[s:s + 512] = j
        worst = max(worst, float(r[np.arange(len(j)), j].max()))
    if worst > tol:
        raise ValueError(f"orbital centres do not sit on atoms (worst mismatch {worst:.3f} A > {tol}); "
                         "is the structure the one the Hamiltonian was computed for?")
    return out


def _bond_pairs(atoms, scale: float = 1.15):
    from ase.neighborlist import natural_cutoffs, neighbor_list
    i, j, d = neighbor_list("ijd", atoms, natural_cutoffs(atoms, mult=scale))
    return i, j, d


def _formula(symbols) -> str:
    c = Counter(symbols)
    return "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(c.items()))


def _components(n: int, edges: Sequence[Tuple[int, int]], members: np.ndarray) -> List[np.ndarray]:
    """Connected components of the sub-graph induced on ``members``."""
    parent = {int(m): int(m) for m in members}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    groups = defaultdict(list)
    for m in parent:
        groups[find(m)].append(m)
    return [np.array(sorted(g)) for g in groups.values()]


# ---------------------------------------------------------------------------------------
# spectral engine: projected DOS of groups of atoms, at a given set of on-site shifts
# ---------------------------------------------------------------------------------------
class _Spectra:
    def __init__(self, hr, atom_of_orb, natoms, kpts, E, sigma, backend, device, kpm_opts):
        self.hr, self.atom_of_orb, self.natoms = hr, atom_of_orb, natoms
        self.kpts, self.E, self.sigma = np.asarray(kpts, float), np.asarray(E, float), float(sigma)
        self.backend, self.kpm_opts = backend, dict(kpm_opts or {})
        self.torch = None
        if backend == "exact" and device != "numpy":
            try:
                import torch
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "numpy"
                if device != "numpy":
                    self.torch, self.dev = torch, torch.device(device)
            except ImportError:
                if device not in ("auto", "numpy"):
                    raise
        self.device = "numpy" if self.torch is None else str(self.dev)
        self._Hk = None

    def _dense_hk(self):
        if self._Hk is None:
            Hs = [self.hr.Hk(k).toarray() for k in self.kpts]
            self._Hk = [self.torch.from_numpy(H).to(self.dev) for H in Hs] if self.torch is not None else Hs
        return self._Hk

    def groups_dos(self, orb_shift: np.ndarray, group_of_atom: np.ndarray, ngroups: int,
                   atom_dos: bool = False):
        """Summed projected DOS (states/eV) of each atom group (``group_of_atom[a]`` in
        0..ngroups-1, or -1 to skip) and optionally of every atom. Returns (G, A or None)."""
        if self.backend == "kpm":
            return self._kpm(orb_shift, group_of_atom, ngroups, atom_dos)
        E, sig = self.E, self.sigma
        g_orb = group_of_atom[self.atom_of_orb]
        wk = 1.0 / len(self.kpts)
        if self.torch is not None:
            T = self.torch
            Et = T.from_numpy(E).to(self.dev)
            sh = T.from_numpy(np.asarray(orb_shift, float)).to(self.dev)
            gi = T.from_numpy(np.where(g_orb < 0, ngroups, g_orb)).to(self.dev)
            ai = T.from_numpy(self.atom_of_orb).to(self.dev)
            G = T.zeros((ngroups + 1, len(E)), dtype=T.float64, device=self.dev)
            A = T.zeros((self.natoms, len(E)), dtype=T.float64, device=self.dev) if atom_dos else None
            for H in self._dense_hk():
                w, v = T.linalg.eigh(H + T.diag(sh.to(H.dtype)))
                sel = (w > E[0] - 6 * sig) & (w < E[-1] + 6 * sig)
                p = (v[:, sel].abs() ** 2)
                g = T.exp(-0.5 * ((Et[None, :] - w[sel, None]) / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
                G += wk * (T.zeros((ngroups + 1, p.shape[1]), dtype=T.float64, device=self.dev)
                           .index_add_(0, gi, p) @ g)
                if atom_dos:
                    A += wk * (T.zeros((self.natoms, p.shape[1]), dtype=T.float64, device=self.dev)
                               .index_add_(0, ai, p) @ g)
            return G[:ngroups].cpu().numpy(), (A.cpu().numpy() if atom_dos else None)
        G = np.zeros((ngroups + 1, len(E)))
        A = np.zeros((self.natoms, len(E))) if atom_dos else None
        gi = np.where(g_orb < 0, ngroups, g_orb)
        for H in self._dense_hk():
            w, v = np.linalg.eigh(H + np.diag(np.asarray(orb_shift, float)))
            sel = (w > E[0] - 6 * sig) & (w < E[-1] + 6 * sig)
            p = np.abs(v[:, sel]) ** 2
            g = np.exp(-0.5 * ((E[None, :] - w[sel, None]) / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
            pg = np.zeros((ngroups + 1, p.shape[1]))
            np.add.at(pg, gi, p)
            G += wk * pg @ g
            if atom_dos:
                pa = np.zeros((self.natoms, p.shape[1]))
                np.add.at(pa, self.atom_of_orb, p)
                A += wk * pa @ g
        return G[:ngroups], A

    def _kpm(self, orb_shift, group_of_atom, ngroups, atom_dos):
        from .ldos import OrbitalGroups, local_dos
        hr = _shifted_hr(self.hr, orb_shift)
        g_orb = group_of_atom[self.atom_of_orb]
        members = {str(g): np.where(g_orb == g)[0] for g in range(ngroups) if np.any(g_orb == g)}
        if atom_dos:
            members.update({f"a{a}": np.where(self.atom_of_orb == a)[0] for a in range(self.natoms)})
        grp = OrbitalGroups(members=members, num_wann=hr.num_wann)
        nk = tuple(max(1, int(round(len(np.unique(self.kpts[:, i]))))) for i in range(3))
        res = local_dos(hr, groups=grp, energies=(self.E[0], self.E[-1]), n_energies=len(self.E),
                        k_mesh=nk, method="kpm", resolution=self.sigma, verbose=False, plot=False,
                        NV=self.kpm_opts.get("NV", 8))
        G = np.zeros((ngroups, len(self.E)))
        for g in range(ngroups):
            if str(g) in res.ldos:
                G[g] = np.interp(self.E, res.energies, res.ldos[str(g)])
        A = None
        if atom_dos:
            A = np.array([np.interp(self.E, res.energies, res.ldos[f"a{a}"]) for a in range(self.natoms)])
        return G, A


def _shifted_hr(hr, orb_shift):
    from .sparse import SparseHR
    return SparseHR(hr.num_wann, np.asarray(hr.on_site, float) + np.asarray(orb_shift, float),
                    hr.rows, hr.cols, hr.Rs, hr.vals, cell=hr.cell, positions=hr.positions)


# ---------------------------------------------------------------------------------------
# band-edge estimation on a projected DOS curve
# ---------------------------------------------------------------------------------------
def _runs(mask):
    """(start, stop) index pairs of the True runs of a boolean array (stop exclusive)."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _gaps(E, l, lo, hi, thr_frac, min_width):
    """Bounded low-DOS windows (states on both sides inside [lo, hi]) of width >= min_width.
    The threshold is relative to the largest DOS in the window."""
    win = (E >= lo) & (E <= hi)
    if not win.any():
        return []
    peak = l[win].max()
    if peak <= 0:
        return []
    low = win & (l < thr_frac * peak)
    out = []
    for s, e in _runs(low):
        e0, e1 = E[s], E[e - 1]
        if e1 - e0 < min_width:
            continue
        if not (np.any(win & (E < e0) & (l >= thr_frac * peak)) and np.any(win & (E > e1) & (l >= thr_frac * peak))):
            continue                                              # unbounded: basis edge, not a gap
        out.append((float(e0), float(e1)))
    return out


def _valence_tops(E, lp, lt, lo, hi, t_exp, thr_frac, min_width):
    """Candidate valence-band tops of a projected DOS ``lp`` inside [lo, hi].

    The threshold is ``thr_frac`` x the VALENCE peak (the projection's maximum within 5 eV below
    the expected top ``t_exp``), so a strong conduction band in the window cannot swamp it. A
    candidate is the start of a low run at least ``min_width`` wide with valence weight below it;
    its upper end is where the projection or the total DOS ``lt`` rises again (or the window ends:
    a conduction band carried by other atoms, or beyond the window, still bounds a gap).
    Returns [(top, gap_end)]."""
    vwin = (E >= max(lo, t_exp - 5.0)) & (E <= min(hi, t_exp + 1.0))
    if not vwin.any():
        return []
    pv = lp[vwin].max()
    if pv <= 0:
        return []
    win = (E >= lo) & (E <= hi)
    low = win & (lp < thr_frac * pv)
    pt = lt[win].max()
    out = []
    for s_, e_ in _runs(low):
        e0 = float(E[s_])
        if not np.any(win & (E < e0) & (lp >= thr_frac * pv)):
            continue                                              # no valence band below
        up = np.where(win & (E > e0 + min_width) & ((lp >= thr_frac * pv) | (lt >= thr_frac * pt)))[0]
        e1 = float(E[up[0]]) if len(up) else float(E[win][-1])
        if e1 - e0 >= min_width:
            out.append((e0, e1))
    return out


def _pick_top(cands, t_exp):
    """The fundamental gap: wide (capped at 2 eV) and near the expected top — so an internal
    valence-band gap or a narrow split by a gap-state bump loses to it."""
    if not cands:
        return None
    return max(cands, key=lambda g: min(g[1] - g[0], 2.0) - 0.5 * abs(g[0] - t_exp))


def _pick_gap(gaps, target):
    """The gap best matching ``target`` = (vb, cb): largest overlap, then nearest centre."""
    if not gaps:
        return None
    t0, t1 = target

    def score(g):
        ov = max(0.0, min(g[1], t1) - max(g[0], t0))
        return (ov, -abs(0.5 * (g[0] + g[1]) - 0.5 * (t0 + t1)))
    return max(gaps, key=score)


def _edge(E, l, gap, thr_frac, mode, window):
    """Refined band edges around ``gap`` and the chosen band reference ('centroid' | 'top').
    The valence top is found by walking UP from the band below the gap while the DOS stays above
    ``thr_frac`` x the local valence peak (so an isolated gap state above the band edge is never
    taken as the edge); the conduction bottom likewise walking down from the band above."""
    e0, e1 = gap
    vwin = (E > e0 - window) & (E <= e0)
    pk = l[vwin].max() if vwin.any() else 0.0
    if pk <= 0:
        return e0, e1, e0
    i = max(int(np.searchsorted(E, e0)) - 1, 0)
    while i + 1 < len(E) and E[i + 1] < e1 and l[i + 1] >= thr_frac * pk:
        i += 1
    top = float(E[i])
    cwin = (E >= e1) & (E < e1 + window)
    pkc = l[cwin].max() if cwin.any() else pk
    j = min(int(np.searchsorted(E, e1)), len(E) - 1)
    while j - 1 >= 0 and E[j - 1] > top and l[j - 1] >= thr_frac * pkc:
        j -= 1
    bot = float(E[j])
    if mode == "top":
        ref = top
    elif mode == "centroid":
        m = (E > top - window) & (E <= top)
        ref = float((E[m] * l[m]).sum() / max(l[m].sum(), 1e-30))
    else:
        raise ValueError(f"edge must be 'centroid' or 'top'; got {mode!r}")
    return top, bot, float(ref)


def _edge_quality(E, l, top, bot):
    dE = E[1] - E[0]
    val = l[(E > top - 8.0) & (E <= top)].sum() * dE
    if val <= 0:
        return float("nan"), float("nan")
    gap = l[(E > top + 0.15) & (E < bot - 0.15)].sum() * dE if bot - top > 0.3 else 0.0
    tail = l[(E > top - 0.3) & (E <= top)].sum() * dE
    return float(gap / val), float(tail / val)


# ---------------------------------------------------------------------------------------
# the method
# ---------------------------------------------------------------------------------------
class ZeroFieldLineup:
    """Zero-field potential lineup of a heterostructure Hamiltonian.

    Parameters
    ----------
    hr : SparseHR
        The model (``SparseHR.load("wannier90_hr.npz")`` or an in-memory object).
    atoms : ase.Atoms
        The structure the model was computed for (orbitals are mapped onto atoms by
        position). pymatgen ``Structure`` is accepted and converted.
    reference : "metal" | str | int | sequence of str/int
        Domains whose level is held fixed. ``"metal"`` fixes every metallic domain at 0
        (their model zero is the Fermi level); with no metal present it falls back to the
        largest gapped domain, which keeps its own level. A label/index (or several) fixes
        those domains — metallic ones at 0, gapped ones at their own interior level unless
        ``reference_level`` is given.
    labels : None | "auto" | str | array
        Domain definition. ``None``/"auto": automatic (cation chemistry + anion bridges).
        A per-atom array (or the name of an ``atoms.arrays`` entry): one domain per label
        and connected component. H atoms always join the domain they are bonded to.
    kinds : dict, optional
        Override the metal/gapped classification, ``{label_or_index: "metal"|"gapped"}``.
    cell_width : float
        Width (A) of the distance bins that define cells within a domain.
    contact_scale, contact_min : float
        Two atoms of different domains are in contact (and define an interface) within
        ``max(contact_scale x (sum of covalent radii), contact_min)`` A — wider than a chemical bond,
        so weakly bonded and van der Waals contacts are found. Domains themselves use bonds.
    joint_depth : float
        Radius (A) within which the model references both sides of an interface jointly — beyond it
        each material relaxes to its own model zero (the gauge drift this method removes). For
        Tailwater V4 the drift sets in between ~3 and ~5 A from a contact; default 4.5 A.
        Interface steps are only ever measured on atoms inside this zone.
    metal_skip : float
        On the insulating side of a metal contact, the first ``metal_skip`` A past the first atom
        (the shell carrying most of the metal-induced gap states) is kept out of the anchor.
    metallized_frac : float
        A cell next to a metal whose projected DOS at E_F exceeds this fraction of its valence peak is
        hybridised into the metal: it has no band reference and keeps the shift of the nearest cell
        that has one (the contact stays as the model predicts it).
    anchor_depth : "auto" | int | dict
        Which distance bin anchors each interface step. ``"auto"``: bin 1 next to a metal (the
        jointly referenced zone past the first shell), the touching bin between two insulators.
    edge : "centroid" | "top" | "onsite"
        Band reference used to MEASURE shifts (alignment and interface steps). ``"onsite"``: no spectrum at all —
        the on-site energies themselves, which is where a model's energy-zero drift lives (a rigid potential
        shift moves every diagonal element of an atom's block by exactly that amount; hoppings carry no zero).
        A cell's reference is the mean, over its atoms not bonded across an interface, of the per-atom probe
        (``onsite_probe``: trace/n of the on-site block, or its deepest element, a core-level-like level) minus
        that species' median in the domain — so like is compared with like (O with O, Hf with Hf), and the
        alignment is exact in one pass. Band edges are still read from the spectrum for the report. ``"centroid"``
        (default): first moment of the cell's projected valence band over ``edge_window`` below
        its top — a rigid potential shift moves it one-to-one, while weak gap-state tails
        (metal- or interface-induced) barely move it. ``"top"``: the threshold valence-band edge,
        which those tails push up by 0.2-0.9 eV next to an interface (measured on toy models with
        a known answer); kept for comparison. Reported band EDGES (``vb``/``cb``) are always
        threshold edges, read on the aligned interior cells.
    cb_threshold : float
        Fraction of the conduction peak (within 6 eV above the gap) that marks the REPORTED conduction
        edge; low (0.05) because s-like conduction bands rise slowly.
    edge_threshold : float or dict
        Fraction of the local band peak that defines a band edge (default 0.2). A dict gives
        per-domain values, ``{"Si": 0.08, "default": 0.2}`` — useful for a small-gap
        semiconductor whose band onset is soft.
    steps : "frozen" | "self_consistent" | "neutrality" | dict
        ``"frozen"``: interface steps measured once on the raw model (the model's own
        prediction). ``"self_consistent"``: re-measured each iteration with the applied rigid
        shifts removed, so the steps include the hybridisation response to the alignment.
        ``"neutrality"``: screened charge-neutrality steps (:mod:`tailwater.neutrality`): each interface
        step is the branch-point alignment of the two layer interiors plus ``S`` x the model's own
        neutrality-level mismatch across the interface zone, with ``S`` from Moench's pinning law and the
        layers' in-situ dielectric constants (``pinning``). Recommended for band offsets: the model's raw steps
        are compressed (about 0.5x on the InterMat benchmark). A dict ``{(label_a, label_b): VB_b - VB_a}``
        imposes valence-band steps (eV) from elsewhere (e.g. one small DFT interface per interface type).
    pinning : "dielectric" | float
        For ``steps="neutrality"``: ``"dielectric"`` (default) or a fixed pinning factor S (0 = full
        charge-neutrality alignment, 1 = the model's own local alignment).
    kgrid : tuple or None
        Gamma-centred mesh; ``None`` picks ``ceil(k_density / |a_i|)`` per direction and 1
        along a vacuum-padded direction.
    backend : "auto" | "exact" | "kpm"
        Spectral engine: dense diagonalisation (numpy, or torch on ``device``) below
        ``exact_max_orbitals``, group-restricted KPM (``tailwater.ldos``) above.
    min_cell_proj : int
        Minimum projection atoms per cell; smaller distance bins merge toward the interface.
    track_tol : float
        If a re-measured cell edge lands more than this (eV) from where the applied shift puts it,
        the search is taken to have jumped to another feature and the rigid expectation is used.
    tol, max_iter, alpha, mixing
        Convergence of the alignment loop: stop when every cell is within ``tol`` eV of its
        domain level; ``alpha`` scales each correction; ``mixing="anderson"`` accelerates.
    model_reach : float
        Approximate reach (A) of the model; a domain whose deepest atom is closer than this
        to a neighbouring domain is flagged (its interface steps are not independent).
    joint_zone : "cells" | "rigid"
        How the jointly referenced zone (atoms within ``joint_depth`` of an interface) is treated.
        ``"cells"``: cut into distance bins like the rest, each flattened onto the domain level.
        ``"rigid"``: one block per interface side that keeps the model's own internal alignment and
        moves as a whole; its band reference is read on its deepest shell (``joint_depth - cell_width``
        to ``joint_depth``, past the first-shell interface chemistry), and only the cells beyond
        ``joint_depth`` — where the model drifts — are flattened. With "cells", a chemically distinct
        interface plane (a sub-oxide Si plane, a metal-induced gap-state shell) is flattened against the
        bulk-like planes behind it, which shifts it by its chemical offset and can pull its states into
        the gap.
    onsite_probe : "trace" | "deepest"
        Per-atom quantity for ``edge="onsite"``.
    rigid_domains : sequence of labels
        Domains that are moved as a whole, with no drift correction inside them: the whole domain is one
        block (the model's own alignment across it is kept, also between its two interfaces), referenced on
        its joint shell like a rigid joint zone. For layers whose cell-to-cell
        variation is chemistry rather than drift — a few-plane semiconductor film with an interface on one
        side and a passivated surface on the other has no bulk-like interior, and flattening its planes
        reshapes its quantum-well states.
    min_interface_bonds : int
        Contacts between two domains form an interface when a connected contact region holds at least
        this many bonds (default 2: a single stray contact in a disordered structure is not an interface).
        A layered stack in a 1x1 in-plane cell is crossed by one bond per interface; use 1 there
        (:func:`tailwater.long_range` does so when it has verified the domains are planar layers).
        With ``stack_axis`` the count is taken over a whole boundary plane.
    stack_axis : int or None
        Lattice vector (0, 1, 2) along which the domains are stacked as planar layers. Contact regions between
        the same two domains that lie on one plane along it (their positions along the stacking normal within
        ``plane_tol`` A) are one interface. A weakly bonded, rough or incommensurate boundary breaks into
        disconnected contact patches; without this each patch is an interface of its own, with its own step
        and cells (a Si/AlN coincidence cell: one real boundary in 16 patches of 1-3 bonds).
        :func:`tailwater.long_range` sets it when it has verified planar layers. None (default): every
        connected contact region is an interface, as for wires, particles and non-layered structures.
    plane_tol : float
        Largest distance (A) along the stacking normal between contact patches of one boundary (with
        ``stack_axis``); patches farther apart belong to different boundaries.
    metal_fermi_zero : bool
        Metals are the energy reference and enter every interface step at 0, their Fermi level. That is the
        model's bulk training convention, but a strained or thin metal slab can sit well off it (V4 Au(111),
        six layers strained onto MoS2: +0.89 eV), which misplaces every layer aligned to it. With True
        (default) each group of touching metal domains (one Fermi level) is first shifted rigidly so that the
        Fermi level of its own block of the Hamiltonian, filled with its valence electrons, is at 0
        (``LineupResult.metal_fermi_shift``).
    zval : dict
        Valence electrons per element overriding tailwater's pseudopotential table (used for the metals' Fermi
        levels).
    neutrality_sc : "auto" | bool
        With ``steps="neutrality"``: re-read interior neutrality levels on the aligned model until the alignment
        stops moving (``neutrality_sc_tol`` eV, at most ``neutrality_sc_max`` passes). "auto" does so for the gapped
        layers on a metal without an interior (only metal neighbours, deepest atom closer than twice
        ``model_reach`` to the interface, e.g. a 2D monolayer), where one pass depends on the model's starting offset
        through the metal-induced gap states; the other layers keep their raw readout. True re-reads every gapped
        layer, False never. The interface zones stay on the raw model.
    ionic_fraction : float
        A domain is referenced on its anions (O 2p, ...) when anions make up at least this fraction
        of its heavy atoms, otherwise on its other heavy atoms — the same atoms in every cell of the
        domain, so a few interfacial anions (an O bridging a substrate Si-Si bond) cannot switch one
        cell to a different band.
    """

    def __init__(self, hr, atoms, reference: Union[str, int, Sequence] = "metal",
                 labels=None, kinds: Optional[dict] = None, reference_level: Optional[float] = None,
                 cell_width: float = 2.0, depth_cutoff: float = 14.0, bond_scale: float = 1.15,
                 contact_scale: float = 1.3, contact_min: float = 3.2,
                 joint_depth: float = 4.5, metal_skip: float = 1.0, metallized_frac: float = 0.1,
                 min_cell_proj: int = 3, track_tol: float = 0.5,
                 anchor_depth: Union[str, int, dict] = "auto", migs_max: float = 0.05,
                 edge: str = "centroid", edge_threshold: Union[float, dict] = 0.2, edge_window: float = 4.0,
                 cb_threshold: float = 0.05,
                 min_gap: float = 0.15, steps: str = "frozen",
                 energy_window: Tuple[float, float] = (-12.0, 8.0), dE: float = 0.01, sigma: float = 0.11,
                 kgrid=None, k_density: float = 36.0, backend: str = "auto", device: str = "auto",
                 exact_max_orbitals: int = 6000, kpm_opts: Optional[dict] = None,
                 tol: float = 0.03, max_iter: int = 20, alpha: float = 1.0, mixing: str = "linear",
                 model_reach: float = 4.0, gap_hint: Optional[Tuple[float, float]] = None,
                 ionic_fraction: float = 0.25, joint_zone: str = "cells", rigid_domains: Sequence = (),
                 onsite_probe: str = "trace", pinning="dielectric", neutrality_opts: Optional[dict] = None,
                 min_interface_bonds: int = 2, stack_axis: Optional[int] = None, plane_tol: float = 3.0,
                 metal_fermi_zero: bool = True, zval: Optional[dict] = None,
                 neutrality_sc: Union[str, bool] = "auto", neutrality_sc_tol: float = 0.01, neutrality_sc_max: int = 8,
                 verbose: bool = True):
        if hasattr(atoms, "sites") and not hasattr(atoms, "get_positions"):       # pymatgen Structure
            from pymatgen.io.ase import AseAtomsAdaptor
            atoms = AseAtomsAdaptor.get_atoms(atoms)
        self.hr, self.atoms = hr, atoms
        self.opts = dict(reference=reference, labels=labels if isinstance(labels, (str, type(None))) else "array",
                         kinds=kinds, reference_level=reference_level, cell_width=cell_width,
                         depth_cutoff=depth_cutoff, bond_scale=bond_scale, contact_scale=contact_scale,
                         contact_min=contact_min, joint_depth=joint_depth,
                         metal_skip=metal_skip, metallized_frac=metallized_frac, min_cell_proj=min_cell_proj,
                         track_tol=track_tol, anchor_depth=anchor_depth,
                         migs_max=migs_max, edge=edge, edge_threshold=edge_threshold, edge_window=edge_window,
                         cb_threshold=cb_threshold,
                         min_gap=min_gap, steps=steps, energy_window=tuple(energy_window), dE=dE, sigma=sigma,
                         kgrid=kgrid, k_density=k_density, backend=backend, device=device,
                         exact_max_orbitals=exact_max_orbitals, kpm_opts=kpm_opts, tol=tol, max_iter=max_iter, alpha=alpha,
                         mixing=mixing, model_reach=model_reach, gap_hint=gap_hint, ionic_fraction=ionic_fraction,
                         joint_zone=joint_zone, rigid_domains=tuple(str(x) for x in rigid_domains),
                         onsite_probe=onsite_probe, pinning=pinning, neutrality_opts=dict(neutrality_opts or {}),
                         min_interface_bonds=int(min_interface_bonds),
                         stack_axis=None if stack_axis is None else int(stack_axis), plane_tol=float(plane_tol),
                         metal_fermi_zero=bool(metal_fermi_zero),
                         zval=dict(zval or {}), neutrality_sc=neutrality_sc, neutrality_sc_tol=float(neutrality_sc_tol),
                         neutrality_sc_max=int(neutrality_sc_max))
        self._labels_in, self.verbose = labels, verbose
        if not (isinstance(steps, dict) or steps in ("frozen", "self_consistent", "neutrality")):
            raise ValueError("steps must be 'frozen', 'self_consistent', 'neutrality' or a dict of imposed steps")
        self._imposed_vb = dict(steps) if isinstance(steps, dict) else None
        steps = "imposed" if isinstance(steps, dict) else steps
        self.opts["steps"] = steps
        if joint_zone not in ("cells", "rigid"):
            raise ValueError("joint_zone must be 'cells' or 'rigid'")
        if edge not in ("centroid", "top", "onsite"):
            raise ValueError("edge must be 'centroid', 'top' or 'onsite'")
        if onsite_probe not in ("trace", "deepest"):
            raise ValueError("onsite_probe must be 'trace' or 'deepest'")
        if mixing not in ("linear", "anderson"):
            raise ValueError("mixing must be 'linear' or 'anderson'")

    # ---- logging ----
    def _log(self, msg):
        if self.verbose:
            print(f"[lineup] {msg}", flush=True)

    # ---- domains ----
    def _detect_domains(self):
        at, o = self.atoms, self.opts
        sym = np.array(at.get_chemical_symbols())
        n = len(at)
        bi, bj, bd = _bond_pairs(at, o["bond_scale"])
        nbr = defaultdict(set)
        dist = defaultdict(dict)
        for a, b, r in zip(bi, bj, bd):
            nbr[int(a)].add(int(b))
            dist[int(a)][int(b)] = min(float(r), dist[int(a)].get(int(b), np.inf))
        self._dist = dist
        heavy = np.array([s != "H" for s in sym])
        labels = self._labels_in
        if isinstance(labels, str) and labels != "auto":
            labels = at.arrays[labels]
        if labels is not None and not (isinstance(labels, str) and labels == "auto"):
            lab = np.asarray(labels).astype(str)
            if len(lab) != n:
                raise ValueError(f"labels has {len(lab)} entries for {n} atoms")
            doms = []
            for L in sorted(set(lab[heavy]), key=lambda x: (len(x), x)):
                members = np.where((lab == L) & heavy)[0]
                edges = [(a, b) for a, b in zip(bi, bj) if lab[a] == L and lab[b] == L]
                comps = _components(n, edges, members)
                for k, c in enumerate(sorted(comps, key=len, reverse=True)):
                    doms.append((L, c, None) if len(comps) == 1 else (f"{L}.{k}", c, L))
        else:
            doms = self._auto_domains(sym, nbr, heavy)
        if not doms:
            # no cation-based domains (e.g. a single-element crystal): the whole crystal is one domain
            doms = [(_formula(sym[heavy]), np.where(heavy)[0], None)]
        # H joins the domain of its bonded (or nearest) heavy atom
        owner = np.full(n, -1)
        for d, (_, c, _b) in enumerate(doms):
            owner[c] = d
        for h in np.where(~heavy)[0]:
            cand = [b for b in nbr[h] if heavy[b]]
            if not cand:
                d = at.get_distances(int(h), np.where(heavy)[0], mic=True)
                cand = [int(np.where(heavy)[0][d.argmin()])]
            owner[h] = owner[cand[0]]
        # merge tiny fragments into the neighbouring domain they bond to most
        min_atoms = 3
        changed = True
        while changed:
            changed = False
            for d in range(len(doms)):
                m = np.where(owner == d)[0]
                if 0 < len(m) < min_atoms:
                    cnt = Counter(owner[b] for a in m for b in nbr[a] if owner[b] != d and owner[b] >= 0)
                    if cnt:
                        owner[m] = cnt.most_common(1)[0][0]
                        changed = True
        used = sorted(set(owner))
        remap = {d: i for i, d in enumerate(used)}
        owner = np.array([remap[d] for d in owner])
        # a split label whose other pieces were all merged away keeps its plain name (SiO2.0 -> SiO2)
        n_base = Counter(doms[d][2] for d in used if doms[d][2] is not None)
        plain = {doms[d][0] for d in used}

        def name_of(d):
            nm, _, base = doms[d]
            return base if base is not None and n_base[base] == 1 and base not in plain else nm
        self.domains = []
        for d_old in used:
            i = remap[d_old]
            m = np.where(owner == i)[0]
            self.domains.append(Domain(index=i, label=str(name_of(d_old)), atoms=m, formula=_formula(sym[m])))
        self.owner = owner
        # interfaces: every spatially connected region of bonds between two domains is its own interface
        # (a periodic superlattice A|B has two, a wire contacted on both ends two, ...)
        # contacts, not only bonds: a weakly bonded or van der Waals contact (Ag on MgO, a 2D layer on an
        # oxide) has cross-domain distances beyond the covalent bond cutoff
        from ase.neighborlist import natural_cutoffs, neighbor_list
        rc = np.array(natural_cutoffs(at, mult=1.0))
        ci, cj, cd = neighbor_list("ijd", at, max(o["contact_min"], 2.0 * rc.max() * o["contact_scale"]))
        cross = defaultdict(list)
        contact_nbr = defaultdict(set)
        for a, b, r in zip(ci, cj, cd):
            da, db = owner[a], owner[b]
            if da == db or r > max(o["contact_scale"] * (rc[a] + rc[b]), o["contact_min"]):
                continue
            contact_nbr[int(a)].add(int(b))
            if da < db:
                cross[(int(da), int(db))].append((int(a), int(b)))
        self.interfaces = []
        P = at.get_positions()
        for (da, db), bonds in sorted(cross.items()):
            region = sorted({x for pr in bonds for x in pr})
            rset = set(region)
            edges = [(p, q) for p in region for q in (nbr[p] | contact_nbr[p]) if q in rset]
            comps = [np.asarray(sorted(int(x) for x in c), int) for c in _components(n, edges, np.array(region))]
            if o["stack_axis"] is not None and len(comps) > 1:
                comps = self._merge_on_planes(comps, o["stack_axis"], o["plane_tol"])
            for comp in comps:
                cs = set(int(x) for x in comp)
                nb = sum(1 for (p, q) in bonds if p in cs)
                if nb >= o["min_interface_bonds"]:
                    self.interfaces.append(Interface(a=da, b=db, n_bonds=int(nb), atoms=np.array(sorted(cs)),
                                                     center=P[sorted(cs)].mean(0)))
        self._nbr = nbr

    def _merge_on_planes(self, comps, axis, tol):
        """Contact regions of one pair of domains grouped by boundary plane: position along the stacking normal (the
        periodic mean of each region's fractional coordinate along ``axis``), regions within ``tol`` A of each other
        in one group (single linkage, periodic)."""
        cell = np.asarray(self.atoms.cell.array, float)
        i, j = [x for x in (0, 1, 2) if x != axis]
        nrm = np.cross(cell[i], cell[j])
        L = float(abs(cell[axis] @ nrm) / np.linalg.norm(nrm))
        frac = self.atoms.get_scaled_positions(wrap=True)[:, axis]
        h = np.array([(np.arctan2(np.sin(2 * np.pi * frac[c]).mean(), np.cos(2 * np.pi * frac[c]).mean())
                       / (2 * np.pi)) % 1.0 * L for c in comps])
        order = np.argsort(h)
        groups = [[int(order[0])]]
        for a, b in zip(order[:-1], order[1:]):
            if h[b] - h[a] < tol:
                groups[-1].append(int(b))
            else:
                groups.append([int(b)])
        if len(groups) > 1 and h[order[0]] + L - h[order[-1]] < tol:      # a plane across the cell boundary
            groups[0] = groups.pop() + groups[0]
        if len(groups) == len(comps):
            return comps                                    # nothing to merge: keep the regions and their order
        groups.sort(key=min)                                # merged groups in the order of their first region
        return [np.asarray(sorted(np.concatenate([comps[k] for k in g])), int) for g in groups]

    def _auto_domains(self, sym, nbr, heavy):
        """Cation chemistry + anion bridges. Cation key = element, marked when most of its bonded
        neighbours are anions (so Si in Si and Si in SiO2 differ, while a metal atom touching an
        oxide stays with its metal); keys that share anions throughout (a ternary compound) are
        merged; anions join the domain of the majority of their bonded cations."""
        n = len(sym)
        anion = np.array([s in ANIONS for s in sym])
        cat = np.where(heavy & ~anion)[0]
        key = {}
        for a in cat:
            hb = [b for b in nbr[a] if heavy[b]]
            frac_all = np.mean([anion[b] for b in hb]) if hb else 0.0
            if sym[a] in METALLIC_ELEMENTS and hb:
                # a metal atom is oxidised when anions dominate its FIRST shell and are a real part of its
                # bonded environment — a contact atom whose nearest neighbours happen to be two O, but
                # which is surrounded by metal, stays metal (Ru at an oxide contact; a small particle)
                dmin = min(self._dist[a][b] for b in hb)
                first = [b for b in hb if self._dist[a][b] < 1.2 * dmin]
                oxidised = np.mean([anion[b] for b in first]) > 0.5 and frac_all > 0.25
            else:
                oxidised = frac_all > 0.5                           # e.g. Si in SiO2 vs Si
            key[a] = sym[a] + ("^" if oxidised else "")
        # second neighbours through a shared anion
        bridge = defaultdict(set)
        for x in np.where(anion)[0]:
            cs = [b for b in nbr[x] if b in key]
            for p in cs:
                for q in cs:
                    if p != q:
                        bridge[p].add(q)
        keys = sorted(set(key.values()))
        rep = {k: k for k in keys}

        def find(k):
            while rep[k] != k:
                k = rep[k]
            return k
        for i, A in enumerate(keys):
            for B in keys[i + 1:]:
                atA = [a for a in cat if key[a] == A]
                atB = [a for a in cat if key[a] == B]
                fAB = np.mean([any(key.get(q) == B for q in bridge[a]) for a in atA]) if atA else 0
                fBA = np.mean([any(key.get(q) == A for q in bridge[b]) for b in atB]) if atB else 0
                if fAB > 0.6 and fBA > 0.6:
                    rep[find(A)] = find(B)
        ckey = {a: find(k) for a, k in key.items()}
        edges = []
        for a in cat:
            for b in nbr[a] | bridge[a]:
                if b in ckey and ckey[b] == ckey[a]:
                    edges.append((a, b))
        doms = []
        for K in sorted(set(ckey.values())):
            members = np.array([a for a in cat if ckey[a] == K])
            for c in sorted(_components(n, edges, members), key=len, reverse=True):
                doms.append((K, c))                                  # keep the oxidised marker until labelling
        owner = np.full(n, -1)
        for d, (_, c) in enumerate(doms):
            owner[c] = d
        compound = {d: "^" in K for d, (K, c) in enumerate(doms)}      # only oxidised-cation domains own anions
        for x in np.where(anion)[0]:
            cs = [owner[b] for b in nbr[x] if b in ckey]
            if cs:
                # an anion bonded to a compound's cations belongs to a compound, never to a metal it
                # merely touches at a contact; among compounds, the majority of its bonded cations. A tie
                # (a common-anion interface, As between Ga and Al) goes to the lower-index domain, so
                # equivalent interfaces are partitioned identically
                comp = [d for d in cs if compound.get(d)]
                cnt = Counter(comp or cs)
                top = max(cnt.values())
                owner[x] = min(d for d, v in cnt.items() if v == top)
            elif len(cat):
                d = self.atoms.get_distances(int(x), cat, mic=True)
                owner[x] = owner[cat[d.argmin()]]
            # else: no cations at all (e.g. a single-element structure) -> leave this atom unassigned
        # label each domain by its formula-ish name; keep order stable
        out = []
        for d, (name, _) in enumerate(doms):
            m = np.where(owner == d)[0]
            els = set(sym[m]) - {"H"}
            if not _is_ionic(sym[m], self.opts["ionic_fraction"]):
                els -= ANIONS                                        # a few interfacial anions do not name it
            els = sorted(els)
            out.append(("".join(els) if len(els) > 1 else name.replace("^", ""), m))
        # unique labels: (label, members, base label when a suffix was added)
        seen = Counter()
        final = []
        for name, m in out:
            seen[name] += 1
            final.append((name, m, None) if seen[name] == 1 else (f"{name}.{seen[name] - 1}", m, name))
        return final

    # ---- cells ----
    def _compute_depths(self):
        """Distance of every atom to the nearest atom on the OTHER side of one of its domain's
        interfaces, which interface that is, and which domain is across it. Atoms farther than
        ``depth_cutoff`` from every interface are interior."""
        from ase.neighborlist import neighbor_list
        at, o = self.atoms, self.opts
        own = self.owner
        other_side = defaultdict(list)                    # atom j -> interfaces where j sits on the far side
        for k, f in enumerate(self.interfaces):
            for j in f.atoms:
                other_side[int(j)].append(k)
        i, j, d = neighbor_list("ijd", at, o["depth_cutoff"])
        depth = np.full(len(at), np.inf)
        facing = np.full(len(at), -1)
        iface = np.full(len(at), -1)
        for a_, b_, r in zip(i, j, d):
            if r >= depth[a_] or own[a_] == own[b_]:
                continue
            for k in other_side.get(int(b_), ()):
                f = self.interfaces[k]
                if own[a_] in (f.a, f.b) and own[b_] in (f.a, f.b):
                    depth[a_], facing[a_], iface[a_] = r, own[b_], k
                    break
        self.depth, self.facing, self.iface_of = depth, facing, iface
        for dom in self.domains:
            fin = np.isfinite(depth[dom.atoms])
            dom.max_depth = float(depth[dom.atoms][fin].max()) if fin.any() else float("inf")

    def _deep_atoms(self, dom):
        m = dom.atoms
        dd = self.depth[m]
        if not np.isfinite(dd).all() or not np.isfinite(dom.max_depth):
            deep = m[~np.isfinite(dd)]
            return deep if len(deep) else m
        return m[dd >= dom.max_depth - self.opts["cell_width"] - 1e-9]

    def _bin(self, depth, dmin, metal_contact):
        """Distance bin. Next to a metal: bin 0 = the first atomic shell (strongest metal-induced gap
        states), bin 1 = the rest of the jointly referenced zone out to ``joint_depth``; next to an
        insulator: bin 0 = the touching shell, capped at ``joint_depth``. Then bins of ``cell_width``."""
        o = self.opts
        J, w, s = o["joint_depth"], o["cell_width"], o["metal_skip"]
        if o["joint_zone"] == "rigid":                         # bin 0 = the whole joint zone, then bins beyond it
            e = max(J, dmin + 0.5)
            return 0 if depth < e else 1 + int((depth - e) // w)
        if metal_contact:
            e1 = dmin + s
            e2 = max(J, e1 + 0.5)
            if depth < e1:
                return 0
            if depth < e2:
                return 1
            return 2 + int((depth - e2) // w)
        e1 = min(dmin + w, max(J, dmin + 0.5))
        if depth < e1:
            return 0
        return 1 + int((depth - e1) // w)

    def _build_cells(self):
        at, o = self.atoms, self.opts
        sym = np.array(at.get_chemical_symbols())
        depth, facing = self.depth, self.facing
        cells = []
        for dom in self.domains:
            m = dom.atoms
            ionic = _is_ionic(sym[m], o["ionic_fraction"])
            rigid_dom = dom.label in o["rigid_domains"]              # no drift correction inside it
            groups = defaultdict(list)
            ifa = self.iface_of
            dmin = {int(k): depth[m][ifa[m] == k].min() for k in set(ifa[m][np.isfinite(depth[m])])}
            if rigid_dom and dmin:
                # one block for the whole domain, filed under its most-bonded interface: a thin layer seen whole
                # by the model (a few-A SiO2 between Si and an oxide) keeps the model's alignment across it
                kmain = max(dmin, key=lambda k: self.interfaces[k].n_bonds)
                groups[(kmain, 0)] = list(m)
            for a in (m if not (rigid_dom and dmin) else []):
                if not np.isfinite(depth[a]):
                    groups[(None, 0)].append(a)
                    continue
                k = int(ifa[a])
                mc = dom.kind == "gapped" and self.domains[int(facing[a])].kind == "metal"
                groups[(k, self._bin(depth[a], dmin[k], mc))].append(a)

            def proj_of(atoms_):
                # one class of atoms for the whole domain: its anions if it is ionic, else its other heavy atoms
                p = [a for a in atoms_ if sym[a] != "H" and (sym[a] in ANIONS) == ionic]
                return p or [a for a in atoms_ if sym[a] != "H"] or list(atoms_)
            # merge bins without enough projection atoms into the neighbour bin toward the interface
            for f in sorted({k[0] for k in groups if k[0] is not None}):
                bins = sorted(b for (ff, b) in groups if ff == f)
                for b in bins[::-1]:
                    if len(proj_of(groups[(f, b)])) < o["min_cell_proj"] and b > 0 and (f, b - 1) in groups:
                        groups[(f, b - 1)] += groups.pop((f, b))
            for (k, b), atoms_ in sorted(groups.items(), key=lambda kv: (kv[0][0] is None, kv[0][0] or 0, kv[0][1])):
                atoms_ = np.array(sorted(atoms_))
                dd = depth[atoms_]
                fdom = None if k is None else (self.interfaces[k].b if self.interfaces[k].a == dom.index else self.interfaces[k].a)
                proj = proj_of(atoms_)
                if (o["joint_zone"] == "rigid" or rigid_dom) and b == 0 and k is not None:
                    # the joint block is referenced on its deepest shell, past the first-shell interface chemistry
                    # (and past the metal-induced gap-state shell next to a metal)
                    Jk = max(o["joint_depth"], dmin[k] + 0.5)
                    mc = dom.kind == "gapped" and self.domains[fdom].kind == "metal"
                    lo = max(Jk - o["cell_width"], dmin[k] + o["metal_skip"]) if mc else Jk - o["cell_width"]
                    shell = [a for a in proj if depth[a] >= lo]
                    proj = shell if len(shell) >= o["min_cell_proj"] else \
                        sorted(proj, key=lambda a: -depth[a])[:o["min_cell_proj"]]
                cells.append(LineupCell(index=len(cells), domain=dom.index, facing=fdom, bin=b, atoms=atoms_,
                                        proj_atoms=np.array(sorted(proj)),
                                        depth=float(np.mean(dd[np.isfinite(dd)])) if np.isfinite(dd).any() else float("inf"),
                                        iface=k))
        self.cells = cells
        self.cell_of_atom = np.full(len(at), -1)
        for c in cells:
            self.cell_of_atom[c.atoms] = c.index

    def _classify(self):
        """Pre-pass: metal or gapped for every domain, and each gapped domain's reference gap, from the
        DOS of its deepest atoms (the region on its own model zero). Elemental domains of a metallic
        element are metals regardless (a small particle's discrete levels look gap-like on a coarse
        mesh); compounds are classified from their spectrum; ``kinds=`` overrides."""
        o = self.opts
        g = np.full(len(self.atoms), -1)
        for dom in self.domains:
            g[self._deep_atoms(dom)] = dom.index
        G, _ = self.spec.groups_dos(np.zeros(self.hr.num_wann), g, len(self.domains))
        n = np.array([max(1, np.sum(g == d.index)) for d in self.domains], float)
        G = G / n[:, None]
        E = self.E
        kinds = {}
        for k_, v in (o["kinds"] or {}).items():
            for d in self.domains:
                if d.label == str(k_) or d.index == k_:
                    kinds[d.index] = v
        sym_all = np.array(self.atoms.get_chemical_symbols())
        gaps, flags = {}, []
        hint = o["gap_hint"]
        for d in self.domains:
            # a metal has no bounded gap anywhere near its zero; a gapped domain's fundamental gap has its
            # valence top near the model zero (the VBM convention) unless hinted. A low-DOS dip far from the zero
            # is not a gap of the domain: amorphous TiSi (a metal, 0.59 states/eV/atom at E_F) dips at -5.6 eV
            t_exp = 0.0 if hint is None else float(hint[0])
            cand = [c for c in _gaps(E, G[d.index], E[0] + 0.5, E[-1] - 0.5, 0.05, o["min_gap"])
                    if abs(c[0] - t_exp) <= GAP_NEAR_ZERO]
            if cand:
                tops = _valence_tops(E, G[d.index], G[d.index], E[0] + 0.5, E[-1] - 0.5, t_exp, 0.2, o["min_gap"])
                g_ = _pick_top(tops, t_exp)
                gaps[d.index] = g_ if g_ is not None else min(cand, key=lambda x: abs(x[0] - t_exp))
            else:
                gaps[d.index] = None
            syms_d = sym_all[d.atoms]
            cations = set(syms_d) - ANIONS - {"H"}
            n_anion = sum(1 for x in syms_d if x in ANIONS)
            elemental_metal = len(cations) == 1 and cations <= METALLIC_ELEMENTS and n_anion <= 0.1 * len(syms_d)
            d.kind = kinds.get(d.index, "metal" if (elemental_metal or gaps[d.index] is None) else "gapped")
            if d.kind == "gapped" and gaps[d.index] is None:
                raise ValueError(f"domain {d.label} was declared gapped but no gap was found in its spectrum")
            if d.kind == "metal" and n_anion > 0 and not elemental_metal:
                flags.append(dict(flag="anion_domain_metallic", domain=d.label,
                                  msg=f"domain {d.label} contains anions but shows no gap; treated as metal "
                                      f"(pass kinds={{'{d.label}': 'gapped'}} to override)"))
        return gaps, flags

    # ---- k-mesh ----
    def _kmesh(self):
        o = self.opts
        if o["kgrid"] is not None:
            nk = tuple(int(x) for x in o["kgrid"])
        else:
            cell = np.asarray(self.atoms.cell.array, float)
            P = self.atoms.get_scaled_positions(wrap=True)
            nk = []
            for ax in range(3):
                L = np.linalg.norm(cell[ax])
                if not self.atoms.pbc[ax] or L < 1e-6:
                    nk.append(1)
                    continue
                s = np.sort(P[:, ax])
                gapfrac = np.max(np.diff(np.concatenate([s, [s[0] + 1.0]])))
                vac = gapfrac * L > 8.0                                    # vacuum-padded direction
                nk.append(1 if vac else max(1, int(np.ceil(o["k_density"] / L))))
            nk = tuple(nk)
        grids = [(np.arange(n) - n // 2) / n for n in nk]
        kp = np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, 3)
        return nk, kp

    # ---- measurement ----
    def _measure(self, orb_shift, atom_dos=False):
        """-> (proj, total, atom): per-cell DOS per projection atom, per-cell total DOS per atom
        (gap finding / conduction edge), and optionally every atom's DOS."""
        nc = len(self.cells)
        G, A = self.spec.groups_dos(orb_shift, self._group, 2 * nc, atom_dos=atom_dos)
        nproj = np.array([max(1, len(c.proj_atoms)) for c in self.cells], float)
        nall = np.array([max(1, len(c.atoms)) for c in self.cells], float)
        return G[:nc] / nproj[:, None], (G[:nc] + G[nc:]) / nall[:, None], A

    def _cell_edges(self, cellPROJ, cellTOT, expect, wide=False):
        """Band edges of every gapped cell; ``expect[c]`` = (vb, cb) interval to match. The gap is
        found on the cell's TOTAL DOS (the conduction band lives mostly on cations, so an anion
        projection alone cannot bound it); the valence reference and the quality metrics come from
        the projection. ``wide`` (the raw pass) searches 6 eV below / 4 eV above, since a cell next
        to an interface can sit eV away from its domain's interior before the lineup."""
        res = {}
        for c in self.cells:
            if self.domains[c.domain].kind != "gapped":
                continue
            res[c.index] = self._edges(cellPROJ[c.index], cellTOT[c.index], expect[c.index], self._thr(c.domain), wide)
        return res

    def _edges(self, lp, lt, expect, thr, wide=False):
        """(top, bottom, reference, gap weight, edge tail) of one group: projected DOS ``lp``, total DOS ``lt``."""
        o, E = self.opts, self.E
        t0, t1 = expect
        lo, hi = (t0 - 6.0, t1 + 4.0) if wide else (t0 - 3.0, t1 + 3.0)
        cands = _valence_tops(E, lp, lt, max(lo, E[0] + 0.2), min(hi, E[-1] - 0.2), t0, thr, o["min_gap"])
        g = _pick_top(cands, t0)
        if g is None:
            return (np.nan, np.nan, np.nan, np.nan, np.nan)
        top, _, ref = _edge(E, lp, g, thr, "top" if o["edge"] == "onsite" else o["edge"], o["edge_window"])
        # conduction edge (reported only): first rise of the TOTAL DOS above the gap, threshold vs the
        # conduction peak within 6 eV above it; weak gap states inside the gap are skipped
        cw = (E >= max(g[1], top + o["min_gap"]) - 0.3) & (E < g[1] + 6.0)
        pkc = lt[cw].max() if cw.any() else 0.0
        up = np.where(cw & (lt >= o["cb_threshold"] * pkc))[0] if pkc > 0 else []
        bot = float(E[up[0]]) if len(up) else float("nan")
        gw, tail = _edge_quality(E, lp, top, bot)
        return (top, bot, ref, gw, tail)

    def _onsite_setup(self):
        """Per-atom on-site probe, species medians per domain, and each cell's reference atoms (bulk-like: not
        bonded across an interface; in a rigid joint block only its reference shell)."""
        o = self.opts
        sym = np.array(self.atoms.get_chemical_symbols())
        on = np.real(np.asarray(self.hr.on_site))
        oa = self.atom_of_orb
        n = len(self.atoms)
        red = np.mean if o["onsite_probe"] == "trace" else np.min
        t = np.array([red(on[oa == a]) if np.any(oa == a) else np.nan for a in range(n)])
        own = self.owner
        # bulk-like: heavy, not bonded across an interface, not passivated (Si-H is surface chemistry)
        bulk = np.array([sym[a] != "H" and not any(own[b] != own[a] or sym[b] == "H" for b in self._nbr[a])
                         for a in range(n)])
        # like is compared with like: one constant per species and domain. (Finer groups — by coordination, say —
        # are tempting for amorphous layers, but any group that is confined to one region, such as a surface or
        # interface layer, absorbs that region's drift into its own constant.)
        dev = np.full(n, np.nan)
        for d in self.domains:
            for sp in set(sym[d.atoms]) - {"H"}:
                m = (own == d.index) & (sym == sp)
                ref = np.median(t[m & bulk]) if np.any(m & bulk) else np.median(t[m])
                dev[m] = t[m] - ref
        self._onsite_dev = dev
        self._onsite_atoms = {}
        for c in self.cells:
            heavy = np.array([a for a in c.atoms if sym[a] != "H"], int)
            b = heavy[bulk[heavy]] if len(heavy) else heavy
            if c.bin == 0 and c.iface is not None and len(c.proj_atoms) and (o["joint_zone"] == "rigid"
                                                                          or self.domains[c.domain].label in o["rigid_domains"]):
                lo = np.min(self.depth[c.proj_atoms])
                b = b[self.depth[b] >= lo - 1e-9]
            if len(b) < o["min_cell_proj"]:
                b = heavy if len(heavy) else np.asarray(c.atoms)
            self._onsite_atoms[c.index] = b

    def _onsite_ref(self, c):
        return float(np.nanmean(self._onsite_dev[self._onsite_atoms[c.index]]))

    def _thr(self, dom):
        t = self.opts["edge_threshold"]
        if isinstance(t, dict):
            d = self.domains[dom]
            return float(t.get(d.label, t.get(d.index, t.get("default", 0.2))))
        return float(t)

    # ---- levels ----
    def _anchor_cell(self, dom, k, is_metal_contact):
        """Anchor of an interface step on the side of domain ``dom``: the jointly referenced cell.
        Next to a metal, bin 1 (past the first shell, inside ``joint_depth``); otherwise the touching
        cell. ``anchor_depth`` (int or {(domain, facing): int}) overrides."""
        if self.domains[dom].label in self.opts["rigid_domains"]:       # a rigid domain is one block for every interface
            cs = [c for c in self.cells if c.domain == dom and np.isfinite(c.raw_ref)]
            return cs[0] if cs else None
        cs = sorted([c for c in self.cells if c.domain == dom and c.iface == k and np.isfinite(c.raw_ref)],
                    key=lambda c: c.bin)
        if not cs:
            return None
        f = self.interfaces[k]
        facing = f.b if f.a == dom else f.a
        ad = self.opts["anchor_depth"]
        if isinstance(ad, dict):
            ad = ad.get((self.domains[dom].label, self.domains[facing].label), ad.get(self.domains[dom].label, "auto"))
        if isinstance(ad, (int, np.integer)):
            return next((c for c in cs if c.bin >= ad), cs[-1])
        if self.opts["joint_zone"] == "rigid":                  # the joint block (its reference already skips the MIGS shell)
            return cs[0]
        if is_metal_contact:
            return next((c for c in cs if c.bin == 1), cs[0])
        return cs[0]

    def _solve_levels(self, value, imposed=None):
        """Least-squares domain levels from the interface steps; ``value[c]`` is the cell reference
        used in the equations (``imposed[k]`` overrides interface k's step, in level units).
        Returns (levels, rms)."""
        doms = self.domains
        free = [d.index for d in doms if not d.fixed]
        col = {d: i for i, d in enumerate(free)}
        rows, rhs, wts, which = [], [], [], []
        for k, f in enumerate(self.interfaces):
            A, B = doms[f.a], doms[f.b]
            if imposed is not None and k in imposed:
                f.step = float(imposed[k])
            elif A.kind == "metal" and B.kind == "metal":
                if A.fixed and B.fixed:
                    continue
                f.step = 0.0
            elif A.kind == "metal":
                f.step = value[f.anchor_b] - 0.0 if f.anchor_b is not None else np.nan
            elif B.kind == "metal":
                f.step = 0.0 - value[f.anchor_a] if f.anchor_a is not None else np.nan
            else:
                f.step = value[f.anchor_b] - value[f.anchor_a] if (f.anchor_a is not None and f.anchor_b is not None) else np.nan
            if not np.isfinite(f.step):
                continue
            r = np.zeros(len(free))
            b = f.step
            # metal levels enter as 0 (their E_F) — the metal is always fixed
            for d, sgn in ((f.b, 1.0), (f.a, -1.0)):
                if d in col:
                    r[col[d]] += sgn
                else:
                    b -= sgn * (doms[d].level if doms[d].kind != "metal" else 0.0)
            rows.append(r)
            rhs.append(b)
            wts.append(f.weight)
            which.append(k)
        levels = {d.index: (d.level if d.fixed else np.nan) for d in doms}
        if free:
            Amat = np.array(rows) if rows else np.zeros((0, len(free)))
            undetermined = [doms[d].label for d in free if not rows or not np.any(Amat[:, col[d]] != 0)]
            if undetermined:
                raise RuntimeError(f"domains not connected to a reference through an interface: {undetermined}")
            sw = np.sqrt(np.array(wts))
            x, *_ = np.linalg.lstsq(Amat * sw[:, None], np.array(rhs) * sw, rcond=None)
            for d in free:
                levels[d] = float(x[col[d]])
        for f in self.interfaces:
            f.residual = np.nan
        res = []
        for k in which:
            f = self.interfaces[k]
            la = 0.0 if doms[f.a].kind == "metal" else levels[f.a]
            lb = 0.0 if doms[f.b].kind == "metal" else levels[f.b]
            f.residual = float((lb - la) - f.step)
            res.append(f.residual)
        rms = float(np.sqrt(np.mean(np.square(res)))) if res else 0.0
        return levels, rms

    def _relevel(self, cell_shift, flags):
        """Screened-neutrality (or imposed) valence-band steps -> new domain levels; every cell of a gapped domain
        moves rigidly by (new level - old level). Interior VBMs and neutrality levels are read on the raw model's
        central slab of each layer (natural occupations, smallest drift), the interface zones on the raw model; both
        groups are taken in the layer's stoichiometry (``neutrality_opts=dict(stoich=False)`` switches that off).

        A gapped layer on a metal with no interior (only metal neighbours, thinner than twice the model's reach, e.g.
        a 2D monolayer) has its neutrality level read where the metal-induced gap states of the CURRENT alignment
        sit, so one pass depends on the model's arbitrary starting offset. There (``neutrality_sc="auto"``) that
        layer's interior levels are re-read on the aligned model and the steps re-solved until the levels stop
        moving. The other layers keep their raw readout (on an aligned model whose Fermi level crosses a thick
        layer's bands, e.g. a degenerate Si film, the occupied/empty split would corrupt it), and the interface zones
        (the D term) stay on the raw model. ``neutrality_sc=True`` re-reads every gapped layer."""
        from . import neutrality as NT
        o = self.opts
        no = dict(o["neutrality_opts"])
        dev = self.spec.device if self.spec.torch is not None else "numpy"
        old_levels = {d.index: d.level for d in self.domains}
        if o["steps"] == "neutrality":
            res = NT.neutrality_steps(self, self.spec.kpts, device=dev, pinning=o["pinning"], **no)
            out = self._levels_from(res["steps"], res["domains"], cell_shift, old_levels)
            sc = o["neutrality_sc"]
            reread = [d.index for d in self.domains if d.kind == "gapped"] if sc is True else \
                (self._thin_at_metal() if sc == "auto" else [])
            if reread:
                change, n_pass, raw = np.inf, 1, res["raw"]
                in_reread = np.array([c.domain in reread for c in self.cells], bool)
                while n_pass < o["neutrality_sc_max"]:
                    shift_atom = np.where(self.cell_of_atom >= 0, out[np.maximum(self.cell_of_atom, 0)], 0.0)
                    hr_int = _shifted_hr(self.hr, shift_atom[self.atom_of_orb])
                    res = NT.neutrality_steps(self, self.spec.kpts, device=dev, pinning=o["pinning"],
                                              hr_interior=hr_int, reread=reread, raw=raw, **no)
                    new = self._levels_from(res["steps"], res["domains"], cell_shift, old_levels,
                                            ref_shift=np.where(in_reread, out, 0.0))
                    change = float(np.max(np.abs(new - out))) if len(out) else 0.0
                    out, n_pass = new, n_pass + 1
                    self._log(f"neutrality self-consistency pass {n_pass}: max level change {change:.3f} eV")
                    if change < o["neutrality_sc_tol"]:
                        break
                flags.append(dict(flag="neutrality_self_consistent", passes=n_pass, last_change_eV=round(change, 4),
                                  converged=bool(change < o["neutrality_sc_tol"]),
                                  domains=[self.domains[i].label for i in reread],
                                  msg=f"gapped layer(s) {[self.domains[i].label for i in reread]} at a metal contact "
                                      "have no interior: their neutrality level was re-read on the aligned model "
                                      "until the alignment stopped moving"))
        else:
            sym = np.array(self.atoms.get_chemical_symbols())
            groups = {}
            for d in self.domains:
                m = d.atoms[sym[d.atoms] != "H"]
                inner = m[~np.isfinite(self.depth[m]) | (self.depth[m] >= o["joint_depth"])]
                groups[d.label] = inner if len(inner) >= 6 else m
            dom_levels = NT.group_levels(self.hr, self.atom_of_orb, sym, groups, self.spec.kpts, device=dev,
                                         n_occ=no.get("n_occ"))
            vb_steps = {}
            for k, f in enumerate(self.interfaces):
                la, lb = self.domains[f.a].label, self.domains[f.b].label
                if (la, lb) in self._imposed_vb:
                    vb_steps[k] = float(self._imposed_vb[(la, lb)])
                elif (lb, la) in self._imposed_vb:
                    vb_steps[k] = -float(self._imposed_vb[(lb, la)])
            res = dict(steps=vb_steps, domains=dom_levels, interfaces=[])
            missing = [(self.domains[f.a].label, self.domains[f.b].label) for k, f in enumerate(self.interfaces)
                       if k not in vb_steps]
            if missing:
                flags.append(dict(flag="steps_not_imposed", interfaces=missing,
                                  msg=f"no imposed step for {missing}: the model's own step is used there"))
            out = self._levels_from(vb_steps, dom_levels, cell_shift, old_levels)
        self.neutrality = res
        self._log("neutrality steps: " + ", ".join(f"{r['domains'][0]}|{r['domains'][1]} {r['step']:+.2f} "
                                                   f"(N {r['N']:+.2f}, D {r['D']:+.2f}, S {r['S']:.2f})"
                                                   for r in res.get("interfaces", [])))
        return out

    def _thin_at_metal(self):
        """Gapped domains whose only neighbours are metals (a 2D layer or film on a metal) and whose deepest atom is
        within twice the model's reach of the interface. A thin layer between a metal and another insulator keeps its
        raw readout: on the aligned model its interior picks up the metal-induced gap states at E_F, which inflate its
        dielectric constant (HfO2 between Al2O3 and Ru: pinning factor 0.85 -> 0.10)."""
        metals = {d.index for d in self.domains if d.kind == "metal"}
        out = []
        for d in self.domains:
            nbrs = {f.b for f in self.interfaces if f.a == d.index} | {f.a for f in self.interfaces if f.b == d.index}
            if d.kind == "gapped" and nbrs and nbrs <= metals and np.isfinite(d.max_depth) \
                    and d.max_depth < 2 * self.opts["model_reach"]:
                out.append(d.index)
        return out

    def _levels_from(self, vb_steps, dom_levels, cell_shift, old_levels, ref_shift=None):
        """Valence-band steps + the layers' VBM readouts -> domain levels (least squares on the domain graph) -> cell
        shifts. dom_levels were read on the raw model (ref_shift None) or on the model shifted by ref_shift per cell."""
        o = self.opts
        # VBM of each gapped domain relative to its level. The readout's own reference is the same central cells in
        # the model it was read on, so VBM - ref is a property of the layer, independent of any rigid shift.
        self._vbm_minus_ref, self._cbm_minus_ref = {}, {}
        for d in self.domains:
            if d.kind != "gapped" or d.label not in dom_levels:
                continue
            deep = [c for c in self.cells if c.domain == d.index and np.isfinite(c.raw_ref)]
            if not deep:
                continue
            dmax = max((c.depth for c in deep if np.isfinite(c.depth)), default=np.inf)
            deep = [c for c in deep if not np.isfinite(c.depth) or c.depth >= dmax - o["cell_width"] - 1e-9] or deep
            ref = float(np.mean([c.raw_ref + (0.0 if ref_shift is None else ref_shift[c.index]) for c in deep]))
            self._vbm_minus_ref[d.index] = float(dom_levels[d.label]["vbm"]) - ref
            cbm = dom_levels[d.label].get("cbm", np.nan)
            if np.isfinite(cbm):
                self._cbm_minus_ref[d.index] = float(cbm) - ref
        imposed = {}
        for k, f in enumerate(self.interfaces):
            A, B = self.domains[f.a], self.domains[f.b]
            if k not in vb_steps:
                continue
            ca = 0.0 if A.kind == "metal" else self._vbm_minus_ref.get(A.index, np.nan)
            cb = 0.0 if B.kind == "metal" else self._vbm_minus_ref.get(B.index, np.nan)
            if np.isfinite(ca) and np.isfinite(cb):
                imposed[k] = float(vb_steps[k]) - cb + ca
        # interfaces without an imposed step keep the step the flattened model shows between the domain levels
        keep = {k: (0.0 if self.domains[f.b].kind == "metal" else old_levels[f.b])
                   - (0.0 if self.domains[f.a].kind == "metal" else old_levels[f.a])
                for k, f in enumerate(self.interfaces) if k not in imposed}
        levels, rms = self._solve_levels({c.index: c.raw_ref for c in self.cells}, imposed={**keep, **imposed})
        for d in self.domains:
            if not d.fixed and d.kind == "gapped":
                d.level = levels[d.index]
        self.closure_rms = rms
        delta = {d.index: d.level - old_levels[d.index] for d in self.domains if d.kind == "gapped"}
        out = cell_shift.copy()
        for c in self.cells:
            if c.domain in delta and np.isfinite(delta[c.domain]):
                out[c.index] += delta[c.domain]
        return out

    def _fill_shifts(self, cell_shift):
        """Cells without a band reference (metallized, or no detectable gap) take the shift of the nearest
        cell that has one on the same side of the same interface (by distance bin), else the domain mean."""
        out = cell_shift.copy()
        for c in self.cells:
            if self.domains[c.domain].kind != "gapped" or np.isfinite(c.raw_ref):
                continue
            same = [x for x in self.cells if x.domain == c.domain and x.iface == c.iface and np.isfinite(x.raw_ref)]
            if same:
                out[c.index] = cell_shift[min(same, key=lambda x: abs(x.bin - c.bin)).index]
            else:
                dom = [x.index for x in self.cells if x.domain == c.domain and np.isfinite(x.raw_ref)]
                out[c.index] = float(np.mean(cell_shift[dom])) if dom else 0.0
        return out

    # ---- main ----
    def _metal_fermi_levels(self, kpts, kT: float = 0.1):
        """Fermi level of every group of touching metal domains (metals in contact share one Fermi level): the
        group's own block of the Hamiltonian (its orbitals only, no coupling to the other domains), filled with its
        valence electrons (Fermi-Dirac, kT eV) on the lineup's k-mesh. Returns {domain index: E_F}."""
        from .neutrality import ZVAL
        table = dict(ZVAL)
        table.update(self.opts.get("zval") or {})
        sym = np.array(self.atoms.get_chemical_symbols())
        metals = [d.index for d in self.domains if d.kind == "metal"]
        parent = {i: i for i in metals}

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for f in self.interfaces:
            if f.a in parent and f.b in parent:
                parent[root(f.a)] = root(f.b)
        groups = defaultdict(list)
        for i in metals:
            groups[root(i)].append(i)
        out = {}
        for members in groups.values():
            atoms_g = np.concatenate([self.domains[i].atoms for i in members])
            blk = np.isin(self.atom_of_orb, atoms_g)
            n_el = float(sum(table.get(x, 0.0) for x in sym[atoms_g]))
            if n_el <= 0 or n_el >= blk.sum():
                continue
            Es = np.concatenate([np.linalg.eigvalsh(self.hr.Hk(k).toarray()[np.ix_(blk, blk)]) for k in kpts])
            nk = len(kpts)
            lo, hi = Es.min() - 1.0, Es.max() + 1.0
            for _ in range(100):
                mu = 0.5 * (lo + hi)
                n = np.sum(1.0 / (1.0 + np.exp(np.clip((Es - mu) / kT, -60, 60)))) / nk
                lo, hi = (mu, hi) if n < n_el else (lo, mu)
            for i in members:
                out[i] = 0.5 * (lo + hi)
        return out

    def run(self) -> "LineupResult":
        import time
        t0 = time.time()
        o = self.opts
        self.atom_of_orb = orbital_atom_map(self.hr, self.atoms)
        self._detect_domains()
        self._compute_depths()
        nk, kp = self._kmesh()
        self.E = np.arange(o["energy_window"][0], o["energy_window"][1] + 0.5 * o["dE"], o["dE"])
        backend = o["backend"]
        if backend == "auto":
            backend = "exact" if self.hr.num_wann <= o["exact_max_orbitals"] else "kpm"
        self.spec = _Spectra(self.hr, self.atom_of_orb, len(self.atoms), kp, self.E, o["sigma"], backend,
                             o["device"], o["kpm_opts"])
        gaps, flags = self._classify()
        self.metal_fermi_shift = {}
        self._metal_atom_shift = np.zeros(len(self.atoms))
        if o["metal_fermi_zero"] and any(d.kind == "metal" for d in self.domains):
            shift = np.zeros(self.hr.num_wann)
            for i, ef in self._metal_fermi_levels(kp).items():
                shift[np.isin(self.atom_of_orb, self.domains[i].atoms)] = -ef
                self._metal_atom_shift[self.domains[i].atoms] = -ef
                self.metal_fermi_shift[self.domains[i].label] = float(-ef)
            if np.any(np.abs(shift) > 1e-6):
                self.hr = _shifted_hr(self.hr, shift)
                self.spec = _Spectra(self.hr, self.atom_of_orb, len(self.atoms), kp, self.E, o["sigma"], backend,
                                     o["device"], o["kpm_opts"])
                self._log("metal Fermi levels re-referenced to 0: " + ", ".join(
                    f"{k} {v:+.3f} eV" for k, v in self.metal_fermi_shift.items()))
        self._build_cells()
        nc = len(self.cells)
        self._group = np.full(len(self.atoms), -1)
        for c in self.cells:
            self._group[c.atoms] = nc + c.index                  # rest of the cell
            self._group[c.proj_atoms] = c.index                  # projection atoms (anions / all)
        self._log(f"{len(self.atoms)} atoms, {self.hr.num_wann} orbitals; {len(self.domains)} domains "
                  f"({', '.join(f'{d.label}:{d.kind}' for d in self.domains)}), {len(self.interfaces)} interfaces, "
                  f"{len(self.cells)} cells; k-mesh {nk}, backend {backend} ({self.spec.device})")
        # ---- raw measurement ----
        shift_atom = np.zeros(len(self.atoms))
        cellP, cellT, rawA = self._measure(shift_atom[self.atom_of_orb], atom_dos=True)
        self.raw_atom_dos = rawA
        # ---- reference domains ----
        ref = o["reference"]
        refs = ref if isinstance(ref, (list, tuple)) else [ref]
        fixed = set()
        for r in refs:
            if r == "metal":
                fixed |= {d.index for d in self.domains if d.kind == "metal"}
            else:
                hit = [d.index for d in self.domains if d.label == str(r) or d.index == r]
                if not hit:
                    raise ValueError(f"reference {r!r} matches no domain; domains: {[d.label for d in self.domains]}")
                fixed |= set(hit)
        if not fixed:
            big = max((d for d in self.domains if d.kind == "gapped"), key=lambda d: len(d.atoms))
            fixed = {big.index}
            flags.append(dict(flag="no_metal_reference", domain=big.label,
                              msg=f"no metallic domain; {big.label} is the reference and keeps its own level "
                                  "(energies are relative to it, not to a Fermi level)"))
        for d in self.domains:
            d.fixed = d.index in fixed or d.kind == "metal"
        # ---- raw cell edges ----
        expect = {c.index: (gaps[c.domain] if gaps[c.domain] is not None else (0.0, 1.0)) for c in self.cells}
        edges = self._cell_edges(cellP, cellT, expect, wide=True)
        for c in self.cells:
            if c.index in edges:
                c.raw_vb, c.raw_cb, c.raw_ref, c.gap_weight, c.edge_tail = edges[c.index]
                c.vb, c.cb, c.ref = c.raw_vb, c.raw_cb, c.raw_ref
        E = self.E
        at0 = (E > -0.3) & (E < 0.3)
        for c in self.cells:
            # a thin cell at a metal contact whose states at E_F are the metal's has no band reference. A rigid domain
            # is one cell for the whole layer: its reference is the layer's, and its bands may sit at the raw E_F
            # simply because the raw model misplaces the layer (Si 0.2 eV above a-TiSi's E_F), which is what the
            # lineup corrects
            if (self.domains[c.domain].kind != "gapped" or c.facing is None
                    or self.domains[c.facing].kind != "metal" or c.bin > 1
                    or self.domains[c.domain].label in o["rigid_domains"]):
                continue
            lp = cellP[c.index]
            pv = lp[(E > -6.0) & (E < 0.0)].max() if np.any((E > -6.0) & (E < 0.0)) else 0.0
            if pv > 0 and lp[at0].mean() > o["metallized_frac"] * pv:
                c.metallized = True
                c.raw_vb = c.raw_cb = c.raw_ref = c.vb = c.cb = c.ref = np.nan
        if o["edge"] == "onsite":
            # the reference is the on-site probe, available whether or not a gap edge was found
            self._onsite_setup()
            for c in self.cells:
                if self.domains[c.domain].kind == "gapped" and not c.metallized:
                    c.raw_ref = c.ref = self._onsite_ref(c)
        met = [c.index for c in self.cells if c.metallized]
        if met:
            flags.append(dict(flag="metallized_cells", cells=met,
                              msg=f"{len(met)} cell(s) next to a metal carry metal states at E_F (no band reference); "
                                  "they keep the shift of the nearest cell with one (the contact is left as the model "
                                  "predicts it)"))
        bad = [c for c in self.cells if self.domains[c.domain].kind == "gapped" and not np.isfinite(c.raw_ref)
               and not c.metallized]
        if bad:
            flags.append(dict(flag="edge_not_found", cells=[c.index for c in bad],
                              msg=f"{len(bad)} cell(s) without a detectable gap take the shift of the nearest cell "
                                  "with one"))
        # fixed gapped reference domains keep their own interior level
        for d in self.domains:
            if d.fixed and d.kind == "gapped":
                deep = [c for c in self.cells if c.domain == d.index and np.isfinite(c.raw_ref)]
                dmax = max((c.depth for c in deep if np.isfinite(c.depth)), default=np.inf)
                deep = [c for c in deep if not np.isfinite(c.depth) or c.depth >= dmax - o["cell_width"] - 1e-9] or deep
                d.level = float(np.mean([c.raw_ref for c in deep])) if o["reference_level"] is None else float(o["reference_level"])
        # ---- anchors ----
        for k, f in enumerate(self.interfaces):
            A, B = self.domains[f.a], self.domains[f.b]
            if A.kind == "gapped":
                c = self._anchor_cell(f.a, k, B.kind == "metal")
                f.anchor_a = None if c is None or not np.isfinite(c.raw_ref) else c.index
            if B.kind == "gapped":
                c = self._anchor_cell(f.b, k, A.kind == "metal")
                f.anchor_b = None if c is None or not np.isfinite(c.raw_ref) else c.index
            f.weight = float(np.sqrt(f.n_bonds))
            for side, ci in (("a", f.anchor_a), ("b", f.anchor_b)):
                if ci is None:
                    continue
                c = self.cells[ci]
                other = self.domains[f.b if side == "a" else f.a]
                if other.kind == "metal" and c.gap_weight >= o["migs_max"]:
                    flags.append(dict(flag="anchor_in_gap_states", interface=[A.label, B.label], cell=ci,
                                      msg=f"anchor cell {ci} ({self.domains[c.domain].label}, bin {c.bin}) still has "
                                          f"{100 * c.gap_weight:.1f}% in-gap weight"))
                deep_tail = [x.edge_tail for x in self.cells if x.domain == c.domain and np.isfinite(x.edge_tail)
                             and (not np.isfinite(x.depth) or x.depth >= self.domains[c.domain].max_depth - o["cell_width"])]
                ref_tail = float(np.median(deep_tail)) if deep_tail else 0.0
                if c.edge_tail > 2.0 * ref_tail + 0.03:
                    flags.append(dict(flag="anchor_edge_on_localized_state", interface=[A.label, B.label], cell=ci,
                                      msg=f"anchor cell {ci} has {100 * c.edge_tail:.1f}% of its valence weight within "
                                          f"0.3 eV of the edge vs {100 * ref_tail:.1f}% in the domain interior "
                                          f"(a localized state at the edge)"))
        # ---- levels from the raw (frozen) steps, or from screened-neutrality / imposed valence-band steps ----
        raw_val = {c.index: c.raw_ref for c in self.cells}
        self.neutrality = None
        levels, rms = self._solve_levels(raw_val)
        for d in self.domains:
            if not d.fixed:
                d.level = levels[d.index]
        self.closure_rms = rms
        self._log("domains: " + ", ".join(f"{d.label}[{d.kind}{'*' if d.fixed else ''}] {d.level:+.2f}"
                                          if d.kind == "gapped" else f"{d.label}[metal*]" for d in self.domains)
                  + f" | step residual rms {rms:.3f} eV")
        # ---- alignment loop ----
        cell_shift = np.zeros(len(self.cells))
        self._jumps = set()
        alpha = o["alpha"]
        hist = []
        Hs, Rs = [], []
        converged = False
        for it in range(1, o["max_iter"] + 1):
            gcells = [c for c in self.cells if self.domains[c.domain].kind == "gapped" and np.isfinite(c.raw_ref)
                      and np.isfinite(c.ref)]
            if o["steps"] == "self_consistent" and it > 1:
                val = {c.index: c.ref - c.shift for c in self.cells}
                levels, rms = self._solve_levels(val)
                for d in self.domains:
                    if not d.fixed:
                        d.level = levels[d.index]
                self.closure_rms = rms
            delta = np.zeros(len(self.cells))
            for c in gcells:
                delta[c.index] = self.domains[c.domain].level - c.ref
            dmax = float(np.abs(delta).max()) if len(gcells) else 0.0
            # adaptive damping: halve the step whenever the residual grows (edge detection is discrete,
            # so an undamped loop can settle into a small limit cycle)
            if hist and dmax > hist[-1]["max_cell_residual"] + 1e-9:
                alpha = max(0.1, alpha * 0.5)
            hist.append(dict(it=it, max_cell_residual=dmax, alpha=alpha, levels={d.label: _f(d.level) for d in self.domains}))
            self._log(f"iter {it}: max |cell - level| {dmax:.3f} eV")
            if dmax < o["tol"]:
                converged = True
                break
            if o["mixing"] == "anderson" and len(Hs) >= 1:
                Hs.append(cell_shift.copy())
                Rs.append(delta.copy())
                Hs, Rs = Hs[-5:], Rs[-5:]
                dR = np.diff(np.array(Rs), axis=0)
                dX = np.diff(np.array(Hs), axis=0)
                g = np.linalg.lstsq(dR.T, delta, rcond=None)[0]
                step = (-(g @ dX) + alpha * (delta - g @ dR))
            else:
                if o["mixing"] == "anderson":
                    Hs.append(cell_shift.copy())
                    Rs.append(delta.copy())
                step = alpha * delta
            cell_shift = self._fill_shifts(cell_shift + step)
            for c in self.cells:
                c.shift = float(cell_shift[c.index])
            if o["edge"] == "onsite":
                # the on-site probe moves exactly with the applied shift: no spectrum needed in the loop
                for c in self.cells:
                    if np.isfinite(c.raw_ref):
                        c.ref = c.raw_ref + c.shift
                        c.vb, c.cb = c.raw_vb + c.shift, c.raw_cb + c.shift
                continue
            shift_atom = np.where(self.cell_of_atom >= 0, cell_shift[np.maximum(self.cell_of_atom, 0)], 0.0)
            cellP, cellT, _ = self._measure(shift_atom[self.atom_of_orb])
            expect = {c.index: (c.raw_vb + c.shift, c.raw_cb + c.shift) if np.isfinite(c.raw_vb) else (0.0, 1.0)
                      for c in self.cells}
            edges = self._cell_edges(cellP, cellT, expect)
            for c in self.cells:
                if c.index not in edges or not np.isfinite(c.raw_ref):   # cells without a raw reference stay out
                    continue
                vb, cb, ref = edges[c.index][:3]
                if c.index in self._jumps or not np.isfinite(vb) or abs(vb - (c.raw_vb + c.shift)) > o["track_tol"]:
                    # the edge search jumped to another feature: from now on this cell follows the rigid
                    # expectation (sticky, so it cannot toggle and drive a limit cycle)
                    c.vb, c.cb, c.ref = c.raw_vb + c.shift, c.raw_cb + c.shift, c.raw_ref + c.shift
                    self._jumps.add(c.index)
                else:
                    c.vb, c.cb, c.ref = vb, cb, ref
        if self._jumps:
            flags.append(dict(flag="edge_tracking_fallback", cells=sorted(self._jumps),
                              msg=f"{len(self._jumps)} cell(s) had an edge search jump > {o['track_tol']} eV from the "
                                  "shifted position at least once; the rigid expectation was used there"))
        if not converged:
            flags.append(dict(flag="not_converged", msg=f"alignment stopped after {o['max_iter']} iterations with a "
                                                         f"largest cell residual of {dmax:.3f} eV (tol {o['tol']})"))
        if o["steps"] in ("neutrality", "imposed"):
            # the loop has flattened every domain onto a level; now move whole domains to the screened-neutrality
            # (or imposed) valence-band steps
            cell_shift = self._relevel(cell_shift, flags)
            for c in self.cells:
                c.shift = float(cell_shift[c.index])
        # ---- final state ----
        shift_atom = np.where(self.cell_of_atom >= 0, cell_shift[np.maximum(self.cell_of_atom, 0)], 0.0)
        cellP_f, cellT_f, finalA = self._measure(shift_atom[self.atom_of_orb], atom_dos=True)
        if o["edge"] == "onsite":
            # band edges for the report, read on the aligned spectrum around where the shifts put them
            expect = {c.index: (c.raw_vb + c.shift, c.raw_cb + c.shift) if np.isfinite(c.raw_vb) else (0.0, 1.0)
                      for c in self.cells}
            fe = self._cell_edges(cellP_f, cellT_f, expect)
            for c in self.cells:
                if c.index in fe and np.isfinite(fe[c.index][0]):
                    c.vb, c.cb = fe[c.index][0], fe[c.index][1]
        for d in self.domains:
            if d.kind != "gapped":
                continue
            cs = [c for c in self.cells if c.domain == d.index and np.isfinite(c.vb)]
            dmax_ = max((c.depth for c in cs if np.isfinite(c.depth)), default=np.inf)
            deep = [c for c in cs if not np.isfinite(c.depth) or c.depth >= dmax_ - o["cell_width"] - 1e-9] or cs
            d.vb = float(np.mean([c.vb for c in deep])) if deep else np.nan
            d.cb = float(np.mean([c.cb for c in deep])) if deep else np.nan
            if d.label in o["rigid_domains"] and deep:
                # a rigid domain is one block per interface side, referenced next to the interface; its reported
                # edges are read on its interior: past the joint zone, short of its outermost layer (a passivated
                # surface), on the domain's projection class
                sym = np.array(self.atoms.get_chemical_symbols())
                ionic = _is_ionic(sym[d.atoms], o["ionic_fraction"])
                dd = self.depth[d.atoms]
                heavy = d.atoms[(sym[d.atoms] != "H")]
                cls = heavy[np.array([(sym[a] in ANIONS) == ionic for a in heavy], bool)] if len(heavy) else heavy
                fin = np.isfinite(self.depth[cls])
                dmx = self.depth[cls][fin].max() if fin.any() else np.inf
                J = max(o["joint_depth"], 0.0)
                inner = cls[fin & (self.depth[cls] >= J) & (self.depth[cls] <= dmx - o["cell_width"])]
                if len(inner) < o["min_cell_proj"]:
                    inner = cls[fin & (self.depth[cls] >= J)] if np.sum(fin & (self.depth[cls] >= J)) >= o["min_cell_proj"] \
                        else cls
                allin = d.atoms[np.isfinite(dd) & (dd >= self.depth[inner].min() - 1e-9) & (dd <= self.depth[inner].max() + 1e-9)] \
                    if np.isfinite(self.depth[inner]).all() else d.atoms
                e = self._edges(finalA[inner].mean(0), finalA[allin].mean(0), (d.vb, d.cb if np.isfinite(d.cb) else d.vb + 1.0),
                                self._thr(d.index))
                if np.isfinite(e[0]):
                    d.vb, d.cb = float(e[0]), float(e[1])
            if np.isfinite(d.max_depth) and d.max_depth < o["model_reach"] and len(
                    [f for f in self.interfaces if d.index in (f.a, f.b)]) >= 2:
                flags.append(dict(flag="thin_domain", domain=d.label,
                                  msg=f"{d.label}: deepest atom is {d.max_depth:.1f} A from a neighbouring domain "
                                      f"(< model reach {o['model_reach']} A); its interface steps are not independent"))
        if self.closure_rms > 0.1:
            flags.append(dict(flag="loop_closure", msg=f"interface steps are not transitive around the domain "
                                                       f"loop(s): residual rms {self.closure_rms:.3f} eV"))
        if self.neutrality is not None:
            outside = []
            for d in self.domains:
                if d.kind == "gapped" and d.index in self._vbm_minus_ref:
                    d.vbm = float(d.level + self._vbm_minus_ref[d.index])
                    cbm = d.level + self._cbm_minus_ref[d.index] if d.index in self._cbm_minus_ref else np.nan
                    d.cbm = float(cbm)
                    # with a metal the energy zero is its Fermi level: a zero-field result that puts E_F inside a
                    # layer's valence or conduction band implies charge transfer (band bending) the model omits
                    if any(x.kind == "metal" for x in self.domains) and (d.vbm > 0.1 or (np.isfinite(cbm) and cbm < -0.1)):
                        outside.append(dict(domain=d.label, vbm=round(d.vbm, 3), cbm=round(float(cbm), 3)))
            if outside:
                flags.append(dict(flag="fermi_level_outside_gap", domains=outside,
                                  msg="the aligned bands put the metal's Fermi level inside the valence or conduction "
                                      "band of " + ", ".join(x["domain"] for x in outside) + ": in equilibrium that "
                                      "layer would take up charge (band bending), which the zero-field lineup does not "
                                      "model; treat its absolute position as an upper bound on the mismatch"))
        orb_shift = shift_atom[self.atom_of_orb]
        tot_atom = shift_atom + self._metal_atom_shift          # relative to the input Hamiltonian
        res = LineupResult(hr=_shifted_hr(self.hr, orb_shift), atoms=self.atoms, domains=self.domains,
                           interfaces=self.interfaces, cells=self.cells, atom_shift=tot_atom,
                           orbital_shift=tot_atom[self.atom_of_orb],
                           owner=self.owner, depth=self.depth, facing=self.facing, energies=self.E,
                           raw_atom_dos=self.raw_atom_dos, atom_dos=finalA, history=hist, flags=flags,
                           converged=converged, closure_rms=self.closure_rms, kmesh=nk,
                           options=self.opts, elapsed=time.time() - t0,
                           has_metal=any(d.kind == "metal" for d in self.domains), neutrality=self.neutrality,
                           metal_fermi_shift=dict(self.metal_fermi_shift))
        for fl in flags:
            self._log(f"FLAG {fl['flag']}: {fl['msg']}")
        self._log(f"done in {res.elapsed:.0f}s; " + ", ".join(
            f"{d.label} VB {d.vb:+.2f} CB {d.cb:+.2f}" for d in self.domains if d.kind == "gapped"))
        return res


# ---------------------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------------------
@dataclass
class LineupResult:
    hr: object
    atoms: object
    domains: List[Domain]
    interfaces: List[Interface]
    cells: List[LineupCell]
    atom_shift: np.ndarray
    orbital_shift: np.ndarray
    owner: np.ndarray
    depth: np.ndarray
    facing: np.ndarray
    energies: np.ndarray
    raw_atom_dos: Optional[np.ndarray]
    atom_dos: Optional[np.ndarray]
    history: list
    flags: list
    converged: bool
    closure_rms: float
    kmesh: tuple
    options: dict
    elapsed: float
    has_metal: bool
    neutrality: Optional[dict] = None
    metal_fermi_shift: dict = field(default_factory=dict)     # rigid shift that put each metal's E_F at 0 (eV)

    # ---- summaries ----
    def domain(self, label) -> Domain:
        for d in self.domains:
            if d.label == str(label) or d.index == label:
                return d
        raise KeyError(label)

    def flat_band(self) -> dict:
        """Band edges of every gapped domain in the aligned (flat-band) state. With a metal
        present the zero is its Fermi level: ``E_F - E_V`` is the p-type barrier / effective
        work function offset, ``E_C - E_F`` the n-type one."""
        out = {}
        for d in self.domains:
            if d.kind != "gapped":
                continue
            e = dict(vb=_f(d.vb), cb=_f(d.cb), gap=_f(d.cb - d.vb), level=_f(d.level))
            if self.has_metal:
                e.update(EF_minus_VB=_f(-d.vb), CB_minus_EF=_f(d.cb))
            out[d.label] = e
        return out

    def vbm_offsets(self) -> dict:
        """Valence-band-MAXIMUM offsets (VBM_b - VBM_a) between every pair of gapped domains sharing an interface,
        available with steps="neutrality" or imposed steps (None otherwise)."""
        out = {}
        for f in self.interfaces:
            A, B = self.domains[f.a], self.domains[f.b]
            if A.kind == "gapped" and B.kind == "gapped":
                out[f"{A.label}|{B.label}"] = _f(B.vbm - A.vbm)
        return out

    def offsets(self) -> dict:
        """Valence-band offsets between every pair of gapped domains sharing an interface (threshold edges; with
        steps="neutrality" prefer vbm_offsets())."""
        out = {}
        for f in self.interfaces:
            A, B = self.domains[f.a], self.domains[f.b]
            if A.kind == "gapped" and B.kind == "gapped":
                out[f"{A.label}|{B.label}"] = _f(B.vb - A.vb)
        return out

    def report(self) -> dict:
        return dict(method="zero-field potential lineup", converged=self.converged,
                    closure_rms=_f(self.closure_rms), kmesh=list(self.kmesh), elapsed_s=round(self.elapsed, 1),
                    reference="Fermi level of the metal(s)" if self.has_metal else
                    "reference domain level (no metal present)",
                    domains=[d.as_dict() for d in self.domains],
                    interfaces=[f.as_dict(self.domains) for f in self.interfaces],
                    flat_band=self.flat_band(), offsets=self.offsets(), vbm_offsets=self.vbm_offsets(), flags=self.flags,
                    neutrality=self.neutrality, metal_fermi_shift=self.metal_fermi_shift,
                    cells=[c.as_dict(self.domains) for c in self.cells], history=self.history,
                    options={k: (v if isinstance(v, (int, float, str, bool, type(None), list, tuple)) else str(v))
                             for k, v in self.options.items()})

    def summary(self) -> str:
        lines = [f"Zero-field lineup: {'converged' if self.converged else 'NOT converged'}, "
                 f"step residual rms {self.closure_rms:.3f} eV, reference = "
                 f"{'E_F of the metal' if self.has_metal else 'reference domain'}"]
        for d in self.domains:
            if d.kind == "metal":
                lines.append(f"  {d.label:14s} metal ({d.formula})")
            else:
                lines.append(f"  {d.label:14s} VB {d.vb:+6.2f}  CB {d.cb:+6.2f}  gap {d.cb - d.vb:5.2f} eV"
                             + (f"  VBM {d.vbm:+6.2f}" if np.isfinite(d.vbm) else "")
                             + f"{'  [reference]' if d.fixed else ''}")
        for f in self.interfaces:
            lines.append(f"  step {self.domains[f.a].label}|{self.domains[f.b].label}: {f.step:+.3f} eV "
                         f"(residual {f.residual:+.3f})" if np.isfinite(f.step) else
                         f"  interface {self.domains[f.a].label}|{self.domains[f.b].label}: metal|metal")
        for fl in self.flags:
            lines.append(f"  ! {fl['flag']}: {fl['msg']}")
        return "\n".join(lines)

    def save(self, directory: str, figures: bool = True) -> str:
        import os
        os.makedirs(directory, exist_ok=True)
        self.hr.save(os.path.join(directory, "lineup_hr.npz"))
        with open(os.path.join(directory, "lineup_report.json"), "w") as fh:
            json.dump(self.report(), fh, indent=1)
        np.savez_compressed(os.path.join(directory, "lineup_data.npz"), energies=self.energies,
                            atom_dos=self.atom_dos if self.atom_dos is not None else np.zeros(0),
                            raw_atom_dos=self.raw_atom_dos if self.raw_atom_dos is not None else np.zeros(0),
                            atom_shift=self.atom_shift, owner=self.owner, depth=self.depth,
                            positions=self.atoms.get_positions(), numbers=self.atoms.numbers)
        if figures:
            self.plot_profile().savefig(os.path.join(directory, "lineup_profile.png"), dpi=150, bbox_inches="tight")
            self.plot_map().savefig(os.path.join(directory, "lineup_map.png"), dpi=150, bbox_inches="tight")
        return directory

    # ---- coordinates ----
    def distance_to_reference(self) -> np.ndarray:
        """Per-atom minimum-image distance to the nearest atom of a fixed (reference) domain."""
        ref_atoms = np.concatenate([d.atoms for d in self.domains if d.fixed])
        out = np.empty(len(self.atoms))
        for s in range(0, len(self.atoms), 256):
            idx = np.arange(s, min(s + 256, len(self.atoms)))
            D = np.array([self.atoms.get_distances(int(i), ref_atoms, mic=True).min() for i in idx])
            out[idx] = D
        own = np.isin(np.arange(len(self.atoms)), ref_atoms)
        out[own] = 0.0
        return out

    # ---- figures ----
    def plot_profile(self, ax=None, coord: str = "reference"):
        """Cell band references before (open) and after (filled) the lineup vs distance from the
        reference domain (``coord="reference"``, any geometry) or a Cartesian axis ("x"|"y"|"z")."""
        import matplotlib.pyplot as plt
        if ax is None:
            fig, ax = plt.subplots(figsize=(7.5, 4.3))
        else:
            fig = ax.figure
        x_atom = self._coord(coord)
        cmap = plt.get_cmap("tab10")
        for d in self.domains:
            if d.kind != "gapped":
                continue
            cs = [c for c in self.cells if c.domain == d.index and np.isfinite(c.raw_vb)]
            x = [float(np.mean(x_atom[c.atoms])) for c in cs]
            o = np.argsort(x)
            col = cmap(d.index % 10)
            ax.plot(np.array(x)[o], np.array([c.raw_vb for c in cs])[o], "o:", mfc="none", color=col, ms=4, lw=0.8)
            ax.plot(np.array(x)[o], np.array([c.vb for c in cs])[o], "o-", color=col, ms=4, lw=1.5,
                    label=f"{d.label}  VB {d.vb:+.2f}")
        for d in self.domains:
            if d.kind == "metal":
                xm = x_atom[d.atoms]
                ax.axvspan(xm.min(), xm.max(), color="0.85", zorder=0)
        ax.axhline(0, color="k", ls="--", lw=0.8)
        ax.set_xlabel("distance from reference domain (Å)" if coord == "reference" else f"{coord} (Å)")
        ax.set_ylabel(("E − E$_F$" if self.has_metal else "E − reference") + " (eV)")
        ax.set_title("valence-band top per cell: open = raw model, filled = zero-field lineup", fontsize=9)
        ax.legend(fontsize=7)
        plt.close(fig)
        return fig

    def plot_map(self, which: str = "aligned", coord: str = "reference", width: float = 0.6,
                 emin: float = -6.0, emax: float = 6.0, ax=None, vmax: Optional[float] = None):
        """LDOS band image (atom-projected DOS spread along ``coord``) — the QuantumATK-style
        picture: position vs energy. ``which``: "aligned" | "raw"."""
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        W = self.atom_dos if which == "aligned" else self.raw_atom_dos
        if W is None:
            raise ValueError("no atom-resolved DOS stored")
        x_atom = self._coord(coord)
        X = np.arange(x_atom.min() - 1.5, x_atom.max() + 1.5, 0.05)
        G = np.exp(-0.5 * ((X[None, :] - x_atom[:, None]) / width) ** 2) / (width * np.sqrt(2 * np.pi))
        M = W.T @ G
        cm = LinearSegmentedColormap.from_list("band_image", [(0, "#150000"), (0.04, "#6a0000"), (0.11, "#ff1010"),
                                                              (0.25, "#ff3b5c"), (0.33, "#241a8c"), (0.45, "#3a40c8"),
                                                              (0.6, "#6f78e6"), (0.75, "#aab0f0"), (0.87, "#c8c850"),
                                                              (1.0, "#fffff0")])
        if ax is None:
            fig, ax = plt.subplots(figsize=(6.5, 4.6))
        else:
            fig = ax.figure
        E = self.energies
        m = (E >= emin) & (E <= emax)
        ax.pcolormesh(X, E[m], M[m], cmap=cm, vmin=0, vmax=vmax or float(np.percentile(M[m], 99.5)),
                      shading="auto", rasterized=True)
        ax.axhline(0, color="w", ls="--", lw=0.8)
        for d in self.domains:
            xd = x_atom[d.atoms]
            ax.text(0.5 * (xd.min() + xd.max()), emax - 0.4, d.label, color="w", ha="center", va="top", fontsize=8)
        ax.set_xlabel("distance from reference domain (Å)" if coord == "reference" else f"{coord} (Å)")
        ax.set_ylabel(("E − E$_F$" if self.has_metal else "E − reference") + " (eV)")
        ax.set_title(f"{'zero-field lineup' if which == 'aligned' else 'raw model'}", fontsize=9)
        plt.close(fig)
        return fig

    def _coord(self, coord):
        if coord == "reference":
            if not hasattr(self, "_dref"):
                self._dref = self.distance_to_reference()
            return self._dref
        ax = {"x": 0, "y": 1, "z": 2}[coord]
        return self.atoms.get_positions()[:, ax]


def zero_field_lineup(hr, atoms, **kw) -> LineupResult:
    """Functional form of :class:`ZeroFieldLineup` — ``ZeroFieldLineup(hr, atoms, **kw).run()``."""
    return ZeroFieldLineup(hr, atoms, **kw).run()


def lineup_ensemble(results: Sequence[LineupResult], quantity: str = "vb") -> dict:
    """Mean and standard deviation of a per-domain quantity ("vb" | "cb" | "level") over an
    ensemble of results for equivalent structures (e.g. independently relaxed seeds)."""
    by = defaultdict(list)
    for r in results:
        for d in r.domains:
            if d.kind == "gapped":
                by[d.label].append(getattr(d, quantity))
    out = {}
    for k, v in by.items():
        v = np.array(v, float)
        out[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                      sem=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, n=int(len(v)),
                      values=v.tolist())
    return out


# ---------------------------------------------------------------------------------------
# command line:  python -m tailwater.lineup structure.extxyz --hr wannier90_hr.npz
# ---------------------------------------------------------------------------------------
def _main(argv=None):
    import argparse
    from ase.io import read
    from .sparse import SparseHR
    ap = argparse.ArgumentParser(prog="python -m tailwater.lineup",
                                 description="Zero-field potential lineup of a heterostructure Hamiltonian.")
    ap.add_argument("structure")
    ap.add_argument("--hr", required=True, help="SparseHR .npz computed for this structure")
    ap.add_argument("--reference", default="metal")
    ap.add_argument("--labels", default=None, help="name of a per-atom array in the structure file (default: auto)")
    ap.add_argument("--edge", default="centroid", choices=["centroid", "top", "onsite"])
    ap.add_argument("--onsite-probe", default="trace", choices=["trace", "deepest"])
    ap.add_argument("--steps", default="frozen", choices=["frozen", "self_consistent"])
    ap.add_argument("--joint-zone", default="cells", choices=["cells", "rigid"])
    ap.add_argument("--rigid-domains", nargs="*", default=[], help="domain labels moved as a whole (no drift correction inside)")
    ap.add_argument("--kgrid", type=int, nargs=3, default=None)
    ap.add_argument("--backend", default="auto", choices=["auto", "exact", "kpm"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--out", default="lineup_out")
    a = ap.parse_args(argv)
    atoms = read(a.structure)
    res = ZeroFieldLineup(SparseHR.load(a.hr), atoms, reference=a.reference, labels=a.labels, edge=a.edge,
                          steps=a.steps, joint_zone=a.joint_zone, rigid_domains=a.rigid_domains, onsite_probe=a.onsite_probe, kgrid=a.kgrid, backend=a.backend, device=a.device,
                          tol=a.tol, max_iter=a.max_iter).run()
    res.save(a.out)
    print(res.summary())
    print(f"-> {a.out}/")


if __name__ == "__main__":
    _main()
