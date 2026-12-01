"""
Crystal-orbital Hamilton population (COHP) and projected DOS from a Tailwater H(R).

This is the Wannier analogue of the COHP / COOP bonding analysis popularised by
Dronskowski & Blochl and the LOBSTER code, computed directly from a Tailwater
tight-binding Hamiltonian -- no DFT and no Wannier90 run required.

Why this module exists
----------------------
The third-party ``pengwann`` package computes the same descriptors (it calls them
WOHP / WOBI) but evaluates them as ``-Re(H_ij) * Re(D_ij)`` -- i.e. it keeps only the
*real part* of each Wannier hopping. Tailwater emits ``H`` in a two-component spinor
(spin-orbit) basis whose off-diagonal gauge can be strongly complex (material
dependent, and unrelated to the physical SOC strength). Dropping ``Im(H)`` then throws
away the ``Im(H).Im(D)`` cross term and can mis-estimate a bond by a factor of ~2
(e.g. diamond Si). This module uses the full complex expression

    COHP_AB(E) = sum_{m in A, n in B} Re[ H_mn(R) . D_mn(E, R) ],

    D_mn(E, R) = sum_{k,s} conj(V[k,m,s]) V[k,n,s] e^{i 2pi k.R} delta(E - e_ks),

which is correct for any (real or complex) Wannier Hamiltonian and reduces to the
pengwann result when ``H`` is real. It has been validated to agree with pengwann to
machine precision on real-gauge systems (see ``pengwann_test/`` in the repo).

Conventions
-----------
* ``e_fermi = 0`` by default -- Tailwater references ``H`` to the Fermi level.
* ``nspin = 1`` by default -- spin is explicit in the spin-orbital basis, so every
  state holds one electron (do NOT double-count spin).
* ``cohp``  : the raw COHP, Dronskowski sign -- **bonding is negative**.
* ``icohp`` : the COHP integrated up to ``e_fermi`` -- bonding is negative, directly
  comparable to LOBSTER ICOHP tables.
* ``.plot()`` shows ``-COHP`` (bonding upward), the usual presentation.

Quick start
-----------
>>> from tailwater import tw_api_call, cohp
>>> paths = tw_api_call(structure, user, pw, "./out", "SiC")
>>> res = cohp(paths["npz"], structure)          # geometry read from the H itself
>>> res.summary()
>>> res.plot(savepath="SiC_cohp.png")
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from ._compat import trapezoid

__all__ = ["cohp", "CohpResult", "Bond"]


# --------------------------------------------------------------------------- #
#  Data structures
# --------------------------------------------------------------------------- #
@dataclass
class Bond:
    """A single atom-atom interaction and its bonding descriptors.

    Attributes
    ----------
    i, j : int
        Atom indices (into the de-duplicated atom list).
    symbol_i, symbol_j : str
        Element symbols.
    R : tuple of int
        Bravais lattice vector of atom ``j``'s image relative to atom ``i``'s home cell.
    distance : float
        Bond length in Angstrom.
    multiplicity : int
        Number of symmetry-equivalent bonds of this type around atom ``i``.
    cohp : ndarray
        COHP(E), Dronskowski sign (bonding < 0).
    wobi : ndarray
        Wannier bond index COOP-like curve (bond-order weighted DOS).
    icohp : float
        COHP integrated to ``e_fermi`` (bonding < 0; compare to LOBSTER ICOHP).
    bond_order : float
        WOBI integrated to ``e_fermi`` (a Wannier bond-order proxy, > 0).
    """

    i: int
    j: int
    symbol_i: str
    symbol_j: str
    R: tuple
    distance: float
    multiplicity: int
    cohp: np.ndarray = field(repr=False)
    wobi: np.ndarray = field(repr=False)
    icohp: float = 0.0
    bond_order: float = 0.0
    # orbital(shell)-resolved decomposition, keyed by (shell_i, shell_j) e.g. ("p","p")
    cohp_by_shell: dict = field(default_factory=dict, repr=False)
    icohp_by_shell: dict = field(default_factory=dict, repr=False)
    wobi_by_shell: dict = field(default_factory=dict, repr=False)
    bond_order_by_shell: dict = field(default_factory=dict, repr=False)

    @property
    def label(self) -> str:
        return f"{self.symbol_i}{self.i}-{self.symbol_j}{self.j}"


@dataclass
class CohpResult:
    """Container for a COHP / pDOS calculation.

    Attributes
    ----------
    energies : ndarray
        Energy grid (eV), referenced so that ``e_fermi`` is at ``e_fermi``.
    e_fermi : float
    total_dos : ndarray
    pdos : dict[str, ndarray]
        Per-atom projected DOS, keyed by ``"<symbol><index>"``.
    pdos_species : dict[str, ndarray]
        Projected DOS summed per element.
    populations : dict[str, float]
        On-site population (pDOS integrated to ``e_fermi``) per atom -- a
        Mulliken-like electron count. (Basis dependent; read trends, not absolutes.)
    bonds : list[Bond]
    method : str
        ``"full-complex"`` (default) or ``"real"`` (pengwann-style).
    n_electrons : float
    gap : float or None
    """

    energies: np.ndarray
    e_fermi: float
    total_dos: np.ndarray
    pdos: dict
    pdos_species: dict
    populations: dict
    bonds: list
    method: str
    n_electrons: float
    gap: Optional[float]
    # orbital(shell)-resolved projected DOS (s/p/d channels)
    pdos_orbital: dict = field(default_factory=dict)
    pdos_species_orbital: dict = field(default_factory=dict)

    # --------------------------------------------------------------------- #
    def as_dict(self) -> dict:
        """JSON-ready dict (arrays as lists, bonds via their dataclass fields)."""
        import dataclasses

        def cv(x):
            if isinstance(x, np.ndarray):
                return x.tolist()
            if isinstance(x, (np.floating, np.integer)):
                return x.item()
            if isinstance(x, dict):
                return {str(k): cv(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [cv(v) for v in x]
            if dataclasses.is_dataclass(x):
                return {f.name: cv(getattr(x, f.name)) for f in dataclasses.fields(x)}
            return x
        return {f.name: cv(getattr(self, f.name)) for f in dataclasses.fields(self)}

    def summary(self) -> str:
        """Return (and print) a compact text summary."""
        lines = [
            f"COHP / pDOS summary  (method={self.method}, E_F={self.e_fermi:+.3f} eV)",
            f"  electrons below E_F : {self.n_electrons:.3f}",
            f"  band gap            : "
            + ("(none - all states occupied or metallic)"
               if self.gap is None else f"{self.gap:.3f} eV"),
            "  on-site populations :",
        ]
        for k, v in self.populations.items():
            lines.append(f"      {k:>6}: {v:6.3f} e-")
        lines.append("  bonds (ICOHP = integrated COHP to E_F; bonding < 0):")
        lines.append(f"      {'bond':<14}{'d (A)':>8}{'mult':>6}"
                     f"{'ICOHP (eV)':>12}{'bond order':>12}")
        for b in self.bonds:
            lines.append(f"      {b.label:<14}{b.distance:8.3f}{b.multiplicity:6d}"
                         f"{b.icohp:12.3f}{b.bond_order:12.3f}")
            if b.icohp_by_shell:
                parts = [f"{si}-{sj}:{v:+.2f}"
                         for (si, sj), v in sorted(b.icohp_by_shell.items(),
                                                   key=lambda kv: kv[1])]
                lines.append(f"          ICOHP by shell: " + "  ".join(parts))
            if b.bond_order_by_shell:
                parts = [f"{si}-{sj}:{v:.3f}"
                         for (si, sj), v in sorted(b.bond_order_by_shell.items(),
                                                   key=lambda kv: -kv[1])
                         if abs(v) > 5e-4]
                lines.append(f"          WOBI  by shell: " + "  ".join(parts))
        out = "\n".join(lines)
        print(out)
        return out

    # --------------------------------------------------------------------- #
    def plot(self, bond: Optional[int] = None, savepath: Optional[str] = None,
             emin: Optional[float] = None, emax: Optional[float] = None,
             orbital: bool = False, quantity: str = "cohp"):
        """Plot pDOS (top) and a bonding descriptor (bottom).

        Parameters
        ----------
        bond : int or None
            Index into ``self.bonds`` to plot. Default: the shortest bond.
        savepath : str or None
            If given, the figure is written here; otherwise it is returned.
        orbital : bool
            If True, colour the pDOS by s/p/d shell and overlay the shell-pair
            decomposition of the bottom descriptor (e.g. s-s, s-p, p-p).
        quantity : {"cohp", "wobi"}
            Bottom panel: ``"cohp"`` plots -COHP (bonding up), ``"wobi"`` plots the
            WOBI / bond-index (bonding up).
        """
        import matplotlib.pyplot as plt

        if not self.bonds:
            raise ValueError("No bonds were computed; nothing to plot.")
        if quantity not in ("cohp", "wobi"):
            raise ValueError("quantity must be 'cohp' or 'wobi'")
        bidx = 0 if bond is None else bond
        b = self.bonds[bidx]
        E = self.energies
        occ = E <= self.e_fermi

        fig, ax = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
        # ---- top: pDOS ----
        ax[0].plot(E, self.total_dos, "k", lw=1.3, label="total")
        if orbital and self.pdos_species_orbital:
            items = sorted(self.pdos_species_orbital.items())
            cmap = plt.cm.tab10(np.linspace(0, 1, max(len(items), 1)))
            for c, (lbl, d) in zip(cmap, items):
                ax[0].fill_between(E, 0, d, alpha=0.5, color=c, label=lbl)
        else:
            cmap = plt.cm.tab10(np.linspace(0, 1, max(len(self.pdos_species), 1)))
            for c, (sym, d) in zip(cmap, self.pdos_species.items()):
                ax[0].fill_between(E, 0, d, alpha=0.45, color=c, label=sym)
        ax[0].axvline(self.e_fermi, color="grey", ls="--", lw=1)
        ax[0].set_ylabel("DOS (states/eV/cell)")
        ax[0].legend(loc="upper left", fontsize=8, ncol=2)
        ax[0].set_title(f"Tailwater H -> {quantity.upper()}  ({self.method}, E_F=0)")

        # ---- bottom: -COHP or WOBI (both bonding-up) ----
        if quantity == "cohp":
            curve = -b.cohp
            by_shell = {k: -v for k, v in b.cohp_by_shell.items()}
            iq = b.icohp_by_shell
            ylabel = "-COHP  (bonding > 0)"
            ann = f"ICOHP(E_F) = {b.icohp:+.2f} eV"
            tcol = "b"
        else:
            curve = b.wobi
            by_shell = dict(b.wobi_by_shell)
            iq = b.bond_order_by_shell
            ylabel = "WOBI  (bond index)"
            ann = f"bond order = {b.bond_order:.3f}"
            tcol = "g"
        ax[1].plot(E, curve, tcol, lw=1.6,
                   label=f"{quantity.upper()} total  {b.label} (d={b.distance:.2f} A)")
        if orbital and by_shell:
            order = sorted(iq, key=lambda k: -abs(iq[k]))
            cmap = plt.cm.Set1(np.linspace(0, 1, 9))
            for c, key in zip(cmap, order[:5]):
                ax[1].plot(E, by_shell[key], lw=1.1, color=c,
                           label=f"{key[0]}-{key[1]}  ({iq[key]:+.2f})")
        elif quantity == "cohp":
            ax[1].fill_between(E, 0, curve, where=occ & (curve > 0), color="b", alpha=0.25)
            ax[1].fill_between(E, 0, curve, where=occ & (curve < 0), color="r", alpha=0.25)
        else:
            ax[1].fill_between(E, 0, curve, where=occ, color="g", alpha=0.2)
        ax[1].axhline(0, color="grey", lw=0.8)
        ax[1].axvline(self.e_fermi, color="grey", ls="--", lw=1)
        ax[1].set_xlabel("E - E_F (eV)")
        ax[1].set_ylabel(ylabel)
        ax[1].legend(loc="upper left", fontsize=8, ncol=2)
        ax[1].text(0.98, 0.05, ann, transform=ax[1].transAxes, ha="right", fontsize=9)
        lo = emin if emin is not None else max(E.min(), self.e_fermi - 18)
        hi = emax if emax is not None else min(E.max(), self.e_fermi + 10)
        ax[1].set_xlim(lo, hi)
        fig.tight_layout()
        if savepath:
            fig.savefig(savepath, dpi=140)
            plt.close(fig)
            return savepath
        return fig


# --------------------------------------------------------------------------- #
#  Geometry helpers
# --------------------------------------------------------------------------- #
def _load_hr(hamiltonian):
    """Return (hr_dict{R:dense complex}, cell(3,3), positions(nw,3), num_wann)."""
    from .sparse import SparseHR

    shr = None
    if isinstance(hamiltonian, SparseHR):
        shr = hamiltonian
    elif isinstance(hamiltonian, (str,)) or hasattr(hamiltonian, "__fspath__"):
        shr = SparseHR.load(str(hamiltonian))
    if shr is not None:
        if shr.cell is None or shr.positions is None:
            raise ValueError(
                "This Hamiltonian carries no geometry (cell/positions). Regenerate it "
                "with a geometry-bearing Tailwater call, or pass `structure=` and "
                "`cell=`/`positions=` explicitly.")
        rd = shr.hr_dict()
        h = {R: (M.toarray() if hasattr(M, "toarray") else np.asarray(M))
             for R, M in rd.items()}
        return h, np.asarray(shr.cell, float), np.asarray(shr.positions, float), shr.num_wann

    raise TypeError(
        "hamiltonian must be a SparseHR or a path to a Tailwater wannier90_hr.npz")


def _group_orbitals_by_atom(positions, cell, tol=1e-2):
    """Cluster per-orbital positions into atoms. Returns (atom_coords, orbital->atom)."""
    frac = positions @ np.linalg.inv(cell)
    atoms = []
    labels = np.empty(len(positions), dtype=int)
    for idx, (p_cart, p_frac) in enumerate(zip(positions, frac)):
        placed = False
        for ai, (ac, _) in enumerate(atoms):
            if np.linalg.norm(p_cart - ac) < tol:
                labels[idx] = ai
                placed = True
                break
        if not placed:
            atoms.append((p_cart, p_frac))
            labels[idx] = len(atoms) - 1
    atom_coords = np.array([a[0] for a in atoms])
    return atom_coords, labels


def _assign_species(atom_coords, cell, structure):
    """Match clustered atom positions to a pymatgen Structure -> element symbols."""
    if structure is None:
        return ["X"] * len(atom_coords)
    inv = np.linalg.inv(cell)
    sym = []
    sfrac = np.array(structure.frac_coords)
    ssym = [str(s.specie) for s in structure]
    for ac in atom_coords:
        f = ac @ inv
        d = sfrac - f
        d -= np.round(d)                       # minimum image in fractional space
        k = int(np.argmin(np.linalg.norm(d @ cell, axis=1)))
        sym.append(ssym[k])
    return sym


def _display_shell(canon: str) -> str:
    return {"s2": "s'", "p2": "p'"}.get(canon, canon)


def _greedy_shells(n):
    """Canonical shell decomposition of an atom block of ``n`` spin-orbitals."""
    order = [("s", 2), ("p", 6), ("d", 10), ("s2", 2), ("p2", 6)]
    out, rem = [], int(n)
    for lbl, num in order:
        if rem >= num:
            out.append(lbl)
            rem -= num
        if rem == 0:
            return out
    return out if rem == 0 else None


def _shells_for_atom(sym, n, proj_map, _NUM, _canon):
    """Ordered shell list spanning an atom's ``n`` spin-orbitals, or None."""
    def _fits(cand):
        try:
            return cand is not None and sum(_NUM[_canon(s)] for s in cand) == n
        except KeyError:
            return False

    if sym in proj_map and _fits(proj_map[sym]):
        return list(proj_map[sym])
    if sym and sym != "X":
        from .orbitals import default_projections_for_element
        for enl in (False, True):
            cand = default_projections_for_element(sym, enlarged=enl)
            if _fits(cand):
                return cand
    return _greedy_shells(n)   # may be None if no canonical layout fits


def _resolve_shells(symbols, atom_orbitals, nw, projections, win_path):
    """Map every orbital to an s/p/d(/s'/p') shell label.

    Returns (orb_shell, atom_slices):
      orb_shell  : object array length nw, shell label per orbital (or None)
      atom_slices: list[dict{shell_label: ndarray of global orbital indices}]
    """
    from .orbitals import _NUM, _canon
    proj_map = {}
    if projections:
        proj_map = {str(k): list(v) for k, v in projections.items()}
    elif win_path:
        try:
            from .orbitals import projections_from_win
            proj_map = projections_from_win(win_path)
        except Exception:
            proj_map = {}

    orb_shell = np.array([None] * nw, dtype=object)
    atom_slices = []
    for a, orbs in enumerate(atom_orbitals):
        n = len(orbs)
        shells = _shells_for_atom(symbols[a], n, proj_map, _NUM, _canon)
        slices = {}
        if shells is not None:
            off, ok = 0, True
            for sh in shells:
                c = _canon(sh)
                num = _NUM.get(c)
                if num is None or off + num > n:
                    ok = False
                    break
                idxs = np.asarray(orbs[off:off + num])
                lbl = _display_shell(c)
                slices.setdefault(lbl, []).append(idxs)
                orb_shell[idxs] = lbl
                off += num
            if not ok or off != n:
                slices = {}
                orb_shell[np.asarray(orbs)] = None
        atom_slices.append({k: np.concatenate(v) for k, v in slices.items()})
    return orb_shell, atom_slices


def _find_bonds(atom_coords, cell, symbols, cutoff, tol, images=2):
    """Detect nearest-neighbour bonds.

    For each atom, the nearest-neighbour shell is every atom image within
    ``tol * d_min`` (``d_min`` = shortest contact), or within an absolute ``cutoff``
    (Angstrom) if given. Returns de-duplicated bond types with multiplicities.
    """
    na = len(atom_coords)
    shifts = np.array([[a, b, c]
                       for a in range(-images, images + 1)
                       for b in range(-images, images + 1)
                       for c in range(-images, images + 1)])
    cart_shifts = shifts @ cell

    raw = []   # (i, j, R, dist)
    for i in range(na):
        contacts = []
        for j in range(na):
            for s, cs in zip(shifts, cart_shifts):
                if i == j and (s == 0).all():
                    continue
                d = np.linalg.norm(atom_coords[j] + cs - atom_coords[i])
                contacts.append((j, tuple(int(x) for x in s), d))
        if not contacts:
            continue
        dmin = min(c[2] for c in contacts)
        thr = cutoff if cutoff is not None else tol * dmin
        for j, R, d in contacts:
            if d <= thr:
                raw.append((i, j, R, d))

    # de-duplicate: keep one representative per (species-pair, rounded distance),
    # count multiplicity around the lower-index atom
    seen = {}
    for i, j, R, d in raw:
        key = (min(symbols[i], symbols[j]), max(symbols[i], symbols[j]), round(d, 3))
        if key not in seen:
            seen[key] = dict(i=i, j=j, R=R, d=d, mult=0)
    for i, j, R, d in raw:
        key = (min(symbols[i], symbols[j]), max(symbols[i], symbols[j]), round(d, 3))
        if seen[key]["i"] == i:
            seen[key]["mult"] += 1
    out = sorted(seen.values(), key=lambda r: r["d"])
    return out


# --------------------------------------------------------------------------- #
#  Main entry point
# --------------------------------------------------------------------------- #
def cohp(hamiltonian, structure=None, *, nk=12, e_fermi=0.0, nspin=1,
         energy_range=None, resolution=0.02, sigma=0.05, pad=2.0,
         bonds="auto", cutoff=None, shell_tol=1.15, max_num_wann=2500,
         method="full-complex", projections=None, win=None):
    """Compute COHP bonding descriptors and projected DOS from a Tailwater H(R).

    Parameters
    ----------
    hamiltonian : SparseHR or str
        A Tailwater :class:`~tailwater.SparseHR` (carrying geometry) or a path to a
        ``wannier90_hr.npz``.
    structure : pymatgen Structure, optional
        Used only to label atoms with element symbols and to set bond cutoffs by
        species. The geometry itself is taken from the Hamiltonian. If omitted, atoms
        are labelled generically (``X0``, ``X1``, ...).
    nk : int
        Monkhorst-Pack mesh density (``nk**3`` k-points, Gamma-shifted).
    e_fermi : float
        Fermi level (default 0.0 -- the Tailwater convention).
    nspin : int
        Electrons per state. Keep at 1 for Tailwater's explicit spin-orbital basis.
    energy_range : (float, float), optional
        Energy window (eV). Default spans the spectrum +- ``pad``.
    resolution, sigma : float
        Energy grid spacing and Gaussian broadening width (eV).
    bonds : {"auto"} or sequence of (i, j) or (i, j, R)
        Which bonds to analyse. ``"auto"`` detects the nearest-neighbour shell.
    cutoff : float, optional
        Absolute bond cutoff (Angstrom). Overrides ``shell_tol`` when set.
    shell_tol : float
        Nearest-neighbour shell tolerance (fraction of the shortest contact).
    max_num_wann : int
        Guard against accidentally diagonalising a huge cell densely.
    method : {"full-complex", "real"}
        ``"full-complex"`` (default, correct for complex/SOC H). ``"real"`` reproduces
        the pengwann ``-Re(H).Re(D)`` behaviour for comparison.
    projections : dict[str, list[str]], optional
        Per-element shell lists (e.g. ``{"Ga": ["s", "p", "d"]}``) for the orbital
        (s/p/d) resolution. If omitted, read from the ``.win`` beside the ``.npz``,
        else inferred from each element and its orbital count.
    win : str, optional
        Explicit path to the Wannier90 ``.win`` for the orbital resolution.

    Returns
    -------
    CohpResult
    """
    h, cell, positions, nw = _load_hr(hamiltonian)
    if nw > max_num_wann:
        raise ValueError(
            f"num_wann={nw} exceeds max_num_wann={max_num_wann}; dense COHP would be "
            "slow/large. Raise max_num_wann or analyse a smaller cell.")
    if method not in ("full-complex", "real"):
        raise ValueError("method must be 'full-complex' or 'real'")

    atom_coords, orb2atom = _group_orbitals_by_atom(positions, cell)
    symbols = _assign_species(atom_coords, cell, structure)
    natom = len(atom_coords)
    atom_orbitals = [np.where(orb2atom == a)[0] for a in range(natom)]

    # orbital (s/p/d) shell map: explicit > sibling .win > inferred from count
    win_path = win
    if win_path is None and (isinstance(hamiltonian, str) or hasattr(hamiltonian, "__fspath__")):
        import os as _os
        d = _os.path.dirname(str(hamiltonian)) or "."
        for cand in ("input.win", "wannier90.win"):
            if _os.path.isfile(_os.path.join(d, cand)):
                win_path = _os.path.join(d, cand)
                break
        if win_path is None:
            import glob as _glob
            hits = _glob.glob(_os.path.join(d, "*.win"))
            win_path = hits[0] if hits else None
    orb_shell, atom_shell_slices = _resolve_shells(
        symbols, atom_orbitals, nw, projections, win_path)

    # ---- H(k) on the MP mesh, diagonalise ----
    g = (np.arange(nk) + 0.5) / nk
    A, B, C = np.meshgrid(g, g, g, indexing="ij")
    ks = np.stack([A.ravel(), B.ravel(), C.ravel()], axis=1)
    Nk = len(ks)
    Rs = np.array(list(h.keys()), dtype=float)
    HR = np.array([h[tuple(int(x) for x in R)] for R in Rs])          # (nR,nw,nw)
    Hk = np.einsum("kr,rij->kij", np.exp(2j * np.pi * (ks @ Rs.T)), HR)
    Hk = 0.5 * (Hk + np.conj(np.transpose(Hk, (0, 2, 1))))           # hermitise
    E, V = np.linalg.eigh(Hk)                                         # (Nk,nw),(Nk,nw,nw)

    if energy_range is None:
        energy_range = (E.min() - pad, E.max() + pad)
    energies = np.arange(energy_range[0], energy_range[1] + resolution, resolution)
    # Broadening operator G (nE, Nk*nw): any energy-resolved descriptor is
    # G @ weight_flat / Nk, where weight_flat are the (k,s)-resolved weights.
    # Build it once and reuse for DOS, pDOS and every bond (fast matmul).
    Efl = E.ravel()                                                  # (Nk*nw,)
    G = np.exp(-((energies[:, None] - Efl[None, :]) ** 2) / sigma) / np.sqrt(np.pi * sigma)
    broaden = lambda wflat: (G @ wflat) / Nk                        # (nE,)

    # ---- occupations / counts ----
    occ_mask = E <= e_fermi
    n_electrons = nspin * occ_mask.sum() / Nk
    vbm = E[E < e_fermi].max() if (E < e_fermi).any() else None
    cbm = E[E >= e_fermi].min() if (E >= e_fermi).any() else None
    gap = (cbm - vbm) if (vbm is not None and cbm is not None and cbm > vbm) else None
    if gap is not None and gap < 1e-3:
        gap = None   # metallic / degenerate at E_F

    # ---- DOS and pDOS ----
    # onsite DOS matrix diagonal = |V[k,m,s]|^2 ; pDOS_atom = sum_{m in atom} ...
    V2 = (np.abs(V) ** 2)                                             # (Nk,nw,nw) [k,m,s]
    pdos = {}
    pdos_species = {}
    populations = {}
    occ_e = energies <= e_fermi
    for a in range(natom):
        w = V2[:, atom_orbitals[a], :].sum(axis=1)                   # (Nk,nw) over m in atom
        d = nspin * broaden(w.ravel())                              # (nE,)
        key = f"{symbols[a]}{a}"
        pdos[key] = d
        pdos_species.setdefault(symbols[a], np.zeros_like(d))
        pdos_species[symbols[a]] += d
        populations[key] = float(trapezoid(d[occ_e], energies[occ_e]))
    total_dos = np.sum(list(pdos.values()), axis=0)

    # ---- orbital (s/p/d) resolved pDOS ----
    pdos_orbital = {}
    pdos_species_orbital = {}
    for a in range(natom):
        for lbl, idxs in atom_shell_slices[a].items():
            if len(idxs) == 0:
                continue
            w = V2[:, idxs, :].sum(axis=1)
            d = nspin * broaden(w.ravel())
            pdos_orbital[f"{symbols[a]}{a}:{lbl}"] = d
            sk = f"{symbols[a]}:{lbl}"
            pdos_species_orbital.setdefault(sk, np.zeros_like(d))
            pdos_species_orbital[sk] += d

    # ---- bonds ----
    if bonds == "auto":
        bond_specs = _find_bonds(atom_coords, cell, symbols, cutoff, shell_tol)
    else:
        bond_specs = []
        for spec in bonds:
            if len(spec) == 2:
                i, j = spec
                # choose the shortest image
                best = None
                for s in np.ndindex(5, 5, 5):
                    R = np.array(s) - 2
                    d = np.linalg.norm(atom_coords[j] + R @ cell - atom_coords[i])
                    if best is None or d < best[1]:
                        best = (tuple(int(x) for x in R), d)
                bond_specs.append(dict(i=i, j=j, R=best[0], d=best[1], mult=1))
            else:
                i, j, R = spec
                R = tuple(int(x) for x in R)
                d = np.linalg.norm(atom_coords[j] + np.array(R) @ cell - atom_coords[i])
                bond_specs.append(dict(i=i, j=j, R=R, d=d, mult=1))

    # density matrix weights for WOBI (bond order): f_ks = occupation
    f_ks = occ_mask.astype(float)                                    # (Nk,nw)

    bond_objs = []
    for spec in bond_specs:
        i, j, R, d, mult = spec["i"], spec["j"], spec["R"], spec["d"], spec["mult"]
        HRb = h.get(tuple(R), None)
        cohp_E = np.zeros(len(energies))
        wobi_E = np.zeros(len(energies))
        shell_Wc = {}          # (shell_i, shell_j) -> (Nk,nw) COHP weight
        shell_Wb = {}          # (shell_i, shell_j) -> (Nk,nw) WOBI weight
        if HRb is not None:
            ph = np.exp(2j * np.pi * (ks @ np.array(R, float)))      # (Nk,)
            # accumulate (k,s)-resolved weights over the orbital-pair block, then
            # broaden once (one matmul) instead of per pair.
            Wcohp = np.zeros((Nk, nw))
            Wwobi = np.zeros((Nk, nw))
            for m in atom_orbitals[i]:
                Vm = np.conj(V[:, m, :])                             # (Nk,nw)
                sm = orb_shell[m]
                for n in atom_orbitals[j]:
                    X = Vm * V[:, n, :] * ph[:, None]                # (Nk,nw) complex
                    if method == "full-complex":
                        # COHP: Re[H_mn . D_mn]; WOBI: Re[conj(P_mn) . D_mn],
                        # P_mn = sum_ks f_ks X_ks / Nk  (complex density-matrix elt).
                        # Integrates to |P_mn|^2 >= 0 (a Mayer-like bond order).
                        wc = np.real(HRb[m, n] * X)                 # keeps Im(H).Im(X)
                        p_mn = np.sum(f_ks * X) / Nk                # complex
                        wb = np.real(np.conj(p_mn) * X)
                    else:  # "real": pengwann-style, drops Im and uses Re(X)
                        reX = np.real(X)
                        wc = np.real(HRb[m, n]) * reX
                        p_mn = np.sum(f_ks * reX) / Nk
                        wb = p_mn * reX
                    Wcohp += wc
                    Wwobi += wb
                    if sm is not None and orb_shell[n] is not None:
                        key = (sm, orb_shell[n])
                        shell_Wc.setdefault(key, np.zeros((Nk, nw)))
                        shell_Wc[key] += wc
                        shell_Wb.setdefault(key, np.zeros((Nk, nw)))
                        shell_Wb[key] += wb
            # Dronskowski COHP(E) = sum Re[H_mn . D_mn(E)]  (bonding < 0)
            cohp_E = broaden(Wcohp.ravel())
            wobi_E = broaden(Wwobi.ravel())
        else:
            warnings.warn(
                f"Hopping for R={R} ({symbols[i]}{i}-{symbols[j]}{j}) is not stored in "
                "H(R); its COHP is zero (bond beyond the model's hopping range).")
        icohp = float(trapezoid(cohp_E[occ_e], energies[occ_e]))
        border = float(trapezoid(wobi_E[occ_e], energies[occ_e]))
        cohp_by_shell = {k: broaden(W.ravel()) for k, W in shell_Wc.items()}
        icohp_by_shell = {k: float(trapezoid(c[occ_e], energies[occ_e]))
                          for k, c in cohp_by_shell.items()}
        wobi_by_shell = {k: broaden(W.ravel()) for k, W in shell_Wb.items()}
        bond_order_by_shell = {k: float(trapezoid(w[occ_e], energies[occ_e]))
                               for k, w in wobi_by_shell.items()}
        bond_objs.append(Bond(
            i=i, j=j, symbol_i=symbols[i], symbol_j=symbols[j], R=tuple(R),
            distance=float(d), multiplicity=int(mult), cohp=cohp_E, wobi=wobi_E,
            icohp=icohp, bond_order=border,
            cohp_by_shell=cohp_by_shell, icohp_by_shell=icohp_by_shell,
            wobi_by_shell=wobi_by_shell, bond_order_by_shell=bond_order_by_shell))

    return CohpResult(
        energies=energies, e_fermi=e_fermi, total_dos=total_dos, pdos=pdos,
        pdos_species=pdos_species, populations=populations, bonds=bond_objs,
        method=method, n_electrons=float(n_electrons), gap=gap,
        pdos_orbital=pdos_orbital, pdos_species_orbital=pdos_species_orbital)
