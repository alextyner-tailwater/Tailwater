"""Fermi level / VBM reference for a *predicted* Wannier Hamiltonian.

The network never predicts the Fermi energy — it predicts ``H(R)``. The Fermi
level is fixed by the electron count: sum the pseudopotential valence charges over
the atoms, fill the predicted spectrum to that count, and reference to the VBM
(gapped) or to the Fermi level itself (metal). This works for any system size —
the electron count is the only per-system physical input, and it scales exactly
with composition, so a 762-atom cell is handled the same way as a 6-atom one.

Typical use, given a predicted ``SparseHR`` and the inference ``Structure``::

    from tailwater.fermi import zval_table_from_pseudo, fermi_from_Hk
    zval = zval_table_from_pseudo("pseudo")                 # {'W': 14.0, 'Se': 16.0, ...}
    syms = [str(s.symbol) for s in structure.species]
    res  = fermi_from_Hk(shr, symbols=syms, zval=zval)      # SOC pseudos -> spinful
    print(res.summary())
    bands = res.eigenvalues        # [nk, nbands], already shifted so VBM (or E_F) == 0

Notes / caveats:
  * ``spinful=True`` (the default) assumes fully-relativistic / SOC pseudos, where
    each Wannier band is a spin-orbital holding ONE electron, so ``n_occ = n_elec``.
    For a spinless model pass ``spinful=False`` (``n_occ = n_elec / 2``).
  * ``z_valence`` includes whatever semicore the pseudo treats as valence. The
    count ``n_occ = sum(z_valence)`` is correct only if the Wannier model spans the
    FULL valence manifold. For a downfolded / frozen-window model that keeps only a
    near-E_F sub-manifold, pass ``n_occ=`` explicitly (electrons inside the window).
  * The metal/insulator decision uses a finite k-mesh, so use a mesh dense enough
    that band-edge k-points are captured (a coarse mesh both invents gaps and misses
    real band edges). For a large supercell the BZ is tiny, so a small mesh suffices.
"""
from __future__ import annotations

import os
import re
import glob
import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union

import numpy as np

__all__ = [
    "zval_table_from_pseudo",
    "count_valence_electrons",
    "fermi_from_Hk",
    "FermiResult",
    "occupied_from_target",
    "Occupancy",
]

# UPF headers come in two flavours: the v2 XML attribute form
# (`z_valence="14.00"`) and the old fixed-format header (`z_valence=" 14.00"` or a
# bare `14.00   Z valence` line). These tolerate both.
_ZVAL_RE = re.compile(r'z_valence\s*=\s*"?\s*([0-9.eEdD+\-]+)', re.I)
_ZVAL_RE2 = re.compile(r'([0-9.eEdD+\-]+)\s+Z\s*valence', re.I)
_ELEM_RE = re.compile(r'element\s*=\s*"?\s*([A-Za-z]{1,2})', re.I)
_SO_RE = re.compile(r'has_so\s*=\s*"?\s*([TF])', re.I)


def _to_float(s: str) -> float:
    return float(s.strip().replace("D", "E").replace("d", "e"))


def zval_table_from_pseudo(pseudo_dir: str, *, require_soc: bool = True) -> dict:
    """Build ``{element: z_valence}`` by parsing every ``*.upf`` in ``pseudo_dir``.

    Reads the ``z_valence`` and ``element`` fields from each pseudopotential header
    (handles both UPF v2 XML and the older fixed header). When ``require_soc`` is
    True, warns for any pseudo whose ``has_so`` flag is not ``T`` — a spinful
    electron count (``n_occ = n_elec``) assumes SOC pseudos.
    """
    files = sorted(glob.glob(os.path.join(pseudo_dir, "*.upf")) +
                   glob.glob(os.path.join(pseudo_dir, "*.UPF")))
    if not files:
        raise FileNotFoundError(f"no .upf files found in {pseudo_dir!r}")
    table: dict = {}
    non_soc = []
    for f in files:
        with open(f, "r", errors="ignore") as fh:
            head = fh.read(16384)
        m = _ZVAL_RE.search(head) or _ZVAL_RE2.search(head)
        if not m:
            warnings.warn(f"{os.path.basename(f)}: no z_valence found; skipped")
            continue
        em = _ELEM_RE.search(head)
        elem = (em.group(1) if em else os.path.basename(f).split(".")[0])
        elem = elem.strip().capitalize()
        table[elem] = _to_float(m.group(1))
        som = _SO_RE.search(head)
        if require_soc and not (som and som.group(1).upper() == "T"):
            non_soc.append(elem)
    if require_soc and non_soc:
        warnings.warn(
            "pseudo(s) without has_so=T — a spinful electron count may be wrong "
            "for: " + ", ".join(sorted(non_soc)))
    return table


def count_valence_electrons(symbols: Sequence[str], zval: dict) -> float:
    """Sum ``z_valence`` over a list of atomic symbols; raise on any missing one."""
    syms = [str(s).strip().capitalize() for s in symbols]
    missing = sorted({s for s in syms if s not in zval})
    if missing:
        raise KeyError(
            f"no z_valence for element(s) {missing}; table has {sorted(zval)}")
    return float(sum(zval[s] for s in syms))


@dataclass
class FermiResult:
    """Outcome of filling a predicted spectrum to the valence-electron count.

    All energies are in the Hamiltonian's own units (eV for a Tailwater H(R)).
    ``mu``/``vbm``/``cbm`` are in the RAW (unshifted) frame; ``eigenvalues`` is
    already shifted so that ``reference`` (VBM if gapped, else E_F) sits at 0.
    """
    n_elec: float
    n_occ: int
    mu: float                       # chemical potential from the filling condition (raw)
    e_fermi: float                  # reported Fermi level (raw frame)
    vbm: Optional[float]            # raw frame; None if metallic
    cbm: Optional[float]            # raw frame; None if metallic
    gap: float                      # CBM - VBM (0.0 if metallic)
    is_gapped: bool
    reference: str                  # "VBM" or "E_F" — the feature placed at 0 below
    zero: float                     # energy subtracted to reach the training frame
    eigenvalues: np.ndarray         # [nk, nbands], shifted so `reference` == 0
    kpts: np.ndarray
    gap_scan: dict = field(default_factory=dict)  # {filling: direct gap} diagnostic

    def summary(self) -> str:
        lines = [
            f"n_elec = {self.n_elec:g}   n_occ = {self.n_occ}   "
            f"nbands = {self.eigenvalues.shape[1]}",
        ]
        if self.is_gapped:
            lines.append(
                f"GAPPED: gap = {self.gap*1e3:.1f} meV   "
                f"VBM = {self.vbm:.4f}  CBM = {self.cbm:.4f} eV (raw)")
            lines.append(
                f"reference = VBM -> 0   (E_F sits mid-gap at "
                f"{self.e_fermi - self.zero:+.4f} eV in the shifted frame)")
        else:
            lines.append(f"METALLIC: E_F = {self.e_fermi:.4f} eV (raw)")
            lines.append("reference = E_F -> 0")
        return "\n".join(lines)


def _as_counts(composition) -> dict:
    """Normalise a composition arg to {element: count}. Accepts a dict, a list of
    per-atom symbols, or a pymatgen Structure (anything with ``.species``)."""
    if hasattr(composition, "species"):
        composition = [str(s.symbol) for s in composition.species]
    if isinstance(composition, dict):
        return {str(k): int(v) for k, v in composition.items()}
    counts: dict = {}
    for s in composition:
        s = str(getattr(s, "symbol", s))
        counts[s] = counts.get(s, 0) + 1
    return counts


@dataclass
class Occupancy:
    """How many orbitals are occupied in a fine-tuned graph's TARGET Hamiltonian.

    The key quantity for extrapolation is ``filling = n_occ / num_wann`` — it is
    *intensive* (same for a 6-atom and a 762-atom cell of the same material), so
    ``n_occ`` for any larger cell is ``filling * num_wann_large`` (use
    :meth:`extrapolate`). ``n_occ`` is what you then pass to
    :func:`fermi_from_Hk` as ``n_occ=`` for a downfolded model.
    """
    n_occ: int
    num_wann: int
    filling: float                 # n_occ / num_wann — intensive, use to extrapolate
    is_gapped: bool
    gap: float
    vbm: Optional[float]
    cbm: Optional[float]
    reference: float               # energy the target is referenced to (0 => VBM/E_F)
    composition: dict              # {element: count} in this cell
    natoms: int
    # orbital-projected occupation of the filled manifold. Bands HYBRIDISE, so
    # these are FRACTIONAL (not integer "10 d filled"): for each occupied state,
    # |amplitude|^2 is summed onto its Wannier orbitals and averaged over k.
    by_character: dict = field(default_factory=dict)   # {"W d": occupied e-} sums to n_occ
    available: dict = field(default_factory=dict)      # {"W d": total orbitals of that kind}
    orbital_occupations: Optional[np.ndarray] = None   # per-Wannier-orbital occupation [num_wann]
    per_atom_occupation: dict = field(default_factory=dict)  # {"W": e-/atom, "Se": e-/atom}

    def extrapolate(self, composition) -> int:
        """Occupied-orbital count for a larger cell, scaled PER ELEMENT.

        Because the occupied manifold puts a different number of electrons on each
        element (and elements contribute different orbital counts), the correct
        scaling is ``n_occ = sum_element  N_element * (electrons per that element)``,
        NOT ``filling * total_orbitals`` — the two agree only at fixed stoichiometry.

        Parameters
        ----------
        composition : dict {element: count}, OR a list of per-atom element symbols,
            OR anything with ``.species`` (a pymatgen Structure) / ``.symbol``.
        """
        counts = _as_counts(composition)
        missing = [e for e in counts if e not in self.per_atom_occupation]
        if missing:
            raise KeyError(
                f"no per-atom occupation for {missing} — the fine-tuned cell had "
                f"only {sorted(self.per_atom_occupation)}. Use a reference cell that "
                f"contains every element of the target system.")
        return int(round(sum(counts[e] * self.per_atom_occupation[e] for e in counts)))

    def summary(self) -> str:
        comp = " ".join(f"{k}{v}" for k, v in sorted(self.composition.items()))
        state = (f"GAPPED gap={self.gap*1e3:.1f} meV" if self.is_gapped
                 else "METALLIC (no gap at the reference)")
        lines = [f"{comp}  ({self.natoms} atoms)",
                 f"  n_occ = {self.n_occ} / num_wann = {self.num_wann}   "
                 f"filling = {self.filling:.6f}",
                 f"  {state}   reference (VBM/E_F) at E = {self.reference:g}"]
        if self.by_character:
            lines.append("  occupied by orbital character (fractional — bands hybridise):")
            for key in sorted(self.by_character):
                lines.append(f"    {key:<6} {self.by_character[key]:6.2f} / "
                             f"{self.available.get(key,0)} orbitals")
        if self.per_atom_occupation:
            lines.append("  electrons/atom in the occupied manifold (scale by atom counts):")
            for e in sorted(self.per_atom_occupation):
                lines.append(f"    {e:<4} {self.per_atom_occupation[e]:.4f} e-/atom")
        return "\n".join(lines)


def _gap_straddling_reference(eigs, reference, gap_tol, pad=1e-6):
    """The band boundary whose gap contains ``reference`` -> ``(n_occ, vbm, cbm, gap)``
    or ``None`` for a metal / no clean gap.

    ``eigs`` is ``[nk, nb]``, ascending in band index.

    When the reference sits exactly ON a band edge — which is precisely the
    served convention for gapped systems, ``"VBM = 0"`` — TWO boundaries pass
    the straddle test: the gap below the reference (whose conduction edge is at
    it) and the gap above it (whose valence edge is at it). The reference *is*
    the valence-band maximum, so the gap above is the right one; returning the
    first match reported the gap below. On the spectrum
    ``[-5,-5,-3,-3,0,0,1,1]`` at ``reference = 0`` (true ``n_occ`` 6, gap 1.0)
    that gave ``n_occ = 4, gap = 3.0``. Hence: keep the LAST match, not the first.

    ``fermi_from_Hk`` does not share this path — it counts band indices — and
    was never affected.
    """
    found = None
    for m in range(1, eigs.shape[1]):
        vm = float(eigs[:, m - 1].max())
        cm = float(eigs[:, m].min())
        if (cm - vm) > gap_tol and (vm - pad) <= reference <= (cm + pad):
            found = (m, vm, cm, cm - vm)
    return found


def occupied_from_target(
    graph,
    *,
    kmesh: Union[int, tuple] = (6, 6, 6),
    kpts: Optional[np.ndarray] = None,
    reference: float = 0.0,
    gap_tol: float = 1e-3,
) -> Occupancy:
    """Count occupied orbitals in a fine-tuned graph's TARGET Hamiltonian.

    The FT graph (from ``prepare_finetune_target`` / a cached ``.pt``) carries
    ``edge_targets`` — the reduced-basis target H(R), already shifted so the Fermi
    level / VBM sits at ``reference`` (0 by default). This rebuilds the target H(k)
    (using the graph's active mask, i.e. the reduced orbital set), finds the band
    gap straddling the reference, and returns the occupied count plus the intensive
    ``filling`` you extrapolate to any cell size with :meth:`Occupancy.extrapolate`.

    Parameters
    ----------
    graph : PyG ``Data`` with ``edge_targets`` + ``node_features``, OR a dict with a
        ``"gdata"`` key (the return of ``prepare_finetune_target``), OR a path to a
        ``.pt`` file holding either of those.
    kmesh, kpts : the fractional k-grid (a large supercell needs only a coarse mesh).
    reference : the energy the target is referenced to (0 for VBM=0 / E_F=0 targets).
    gap_tol : minimum gap (eV) to treat the reference boundary as insulating.
    """
    import torch
    from .subspace_utils import (
        construct_Hk_vectorized_subspace, _build_full_orbital_mapping,
        resolve_R_table,
    )
    from .constants import NeighBrs as _NeighBrs, NUM_ELEMENTS

    # ---- resolve `graph` -> a PyG Data with edge_targets ----
    if isinstance(graph, str):
        graph = torch.load(graph, map_location="cpu", weights_only=False)
    if isinstance(graph, dict) and "gdata" in graph:
        graph = graph["gdata"]
    if not hasattr(graph, "edge_targets"):
        raise ValueError(
            "graph has no `edge_targets` — pass a fine-tuned graph from "
            "prepare_finetune_target (the plain API embeddings.pt has no target).")

    nf = graph.node_features
    mapping, num_wann = _build_full_orbital_mapping(nf)
    if num_wann == 0:
        raise ValueError(
            "no active orbitals in the graph's mask "
            "(node_features[:, 109:109+norb], norb = 18 legacy / 26 V4).")

    # target edge blocks -> complex [num_edges, norb, norb]
    et = graph.edge_targets
    et = et[:, 0] if et.dim() == 5 else et                     # [E,18,18,2]
    edge_cplx = (et[..., 0] + 1j * et[..., 1]).to(torch.complex64)
    inv_data = graph.inv_data.long()

    kused = np.asarray(kpts) if kpts is not None else _gamma_mesh(kmesh)
    kvec = torch.as_tensor(kused, dtype=torch.float32)
    # NEW-format graphs carry their own R table (legacy resolves to _NeighBrs)
    NeighBrs_t, _canon = resolve_R_table(graph, np.asarray(_NeighBrs),
                                         torch.device("cpu"))

    with torch.no_grad():
        Hk = construct_Hk_vectorized_subspace(
            edge_cplx, inv_data, mapping, num_wann, kvec, NeighBrs_t,
            device=torch.device("cpu"), canonical_storage=_canon)
        w, v = torch.linalg.eigh(Hk)            # w ascending [nk,nb]; v[:,:,s] eigenvectors
    eigs = w.cpu().numpy()                       # [nk, num_wann], ascending
    nk, nb = eigs.shape

    # ---- occupied count: the band boundary whose gap straddles the reference ----
    n_occ = None
    vbm = cbm = None
    gap = 0.0
    is_gapped = False
    hit = _gap_straddling_reference(eigs, reference, gap_tol)
    if hit is not None:
        n_occ, vbm, cbm, gap = hit
        is_gapped = True
    if n_occ is None:                                           # metal / no clean gap
        n_occ = int(round(float(np.mean(np.sum(eigs < reference, axis=1)))))
        n_occ = max(1, min(nb - 1, n_occ))

    # ---- orbital-projected occupation (Löwdin population of the occupied bands) ----
    # For each occupied eigenstate, |amplitude|^2 on each Wannier orbital, averaged
    # over k. Sums to n_occ. This is the PER-ATOM/PER-CHARACTER electron count that
    # scales with composition (unlike total filling).
    with torch.no_grad():
        vocc = v[:, :, :n_occ]                                   # [nk, nb, n_occ]
        occ_per_orb = (vocc.abs() ** 2).sum(dim=2).mean(dim=0).cpu().numpy()  # [nb]

    # ---- label each Wannier orbital by (element, shell) via the active mapping ----
    from pymatgen.core import Element
    mapping_np = mapping.cpu().numpy()                    # [N, norb], -1 inactive
    z = nf[:, :NUM_ELEMENTS].argmax(dim=1).cpu().numpy() + 1
    syms = [Element.from_Z(int(zz)).symbol for zz in z]
    elem_of = [None] * num_wann
    shell_of = [None] * num_wann
    # Slot -> shell. The first 18 are the legacy s/p/d prefix; 18-25 are V4's
    # added s'/p'. Iterating the mapping's own width (not a hard-coded 18) is
    # what keeps a 26-slot model from leaving its s'/p' orbitals unlabelled —
    # those Nones then propagate into by_character / per_atom_occupation.
    _norb = mapping_np.shape[1]

    def _shell(k: int) -> str:
        if k < 2:
            return "s"
        if k < 8:
            return "p"
        if k < 18:
            return "d"
        return "s2" if k < 20 else "p2"

    for i in range(nf.shape[0]):
        for k in range(_norb):
            gidx = int(mapping_np[i, k])
            if gidx >= 0:
                elem_of[gidx] = syms[i]
                shell_of[gidx] = _shell(k)

    by_character: dict = {}
    available: dict = {}
    by_element: dict = {}
    for gidx in range(num_wann):
        key = f"{elem_of[gidx]} {shell_of[gidx]}"
        by_character[key] = by_character.get(key, 0.0) + float(occ_per_orb[gidx])
        available[key] = available.get(key, 0) + 1
        by_element[elem_of[gidx]] = by_element.get(elem_of[gidx], 0.0) + float(occ_per_orb[gidx])

    comp: dict = {}
    for s in syms:
        comp[s] = comp.get(s, 0) + 1
    per_atom = {e: by_element[e] / comp[e] for e in by_element}   # electrons/atom in manifold

    return Occupancy(
        n_occ=int(n_occ), num_wann=int(num_wann),
        filling=float(n_occ) / float(num_wann),
        is_gapped=is_gapped, gap=float(max(gap, 0.0)),
        vbm=vbm, cbm=cbm, reference=float(reference),
        composition=comp, natoms=int(nf.shape[0]),
        by_character=by_character, available=available,
        orbital_occupations=occ_per_orb, per_atom_occupation=per_atom,
    )


def _gamma_mesh(n) -> np.ndarray:
    """Gamma-centred uniform fractional k-grid. `n` is an int or a 3-tuple."""
    if np.isscalar(n):
        n = (int(n), int(n), int(n))
    axes = [np.arange(ni) / float(ni) for ni in n]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid


def _fill_mu(eigs: np.ndarray, n_occ: float, kT: float) -> float:
    """Bisection: chemical potential where mean-over-k Fermi occupation == n_occ.

    Occupation per k = sum_n f((eps - mu)/kT); averaged over k it must equal n_occ
    (n_occ already carries the spin factor). Returns E_F for a metal and a mid-gap
    value for an insulator.
    """
    lo, hi = float(eigs.min()) - 10.0, float(eigs.max()) + 10.0

    def occ(mu):
        x = np.clip((eigs - mu) / kT, -50.0, 50.0)
        return float(np.mean(np.sum(1.0 / (1.0 + np.exp(x)), axis=1)))

    for _ in range(200):
        mu = 0.5 * (lo + hi)
        if occ(mu) > n_occ:
            hi = mu
        else:
            lo = mu
    return 0.5 * (lo + hi)


def fermi_from_Hk(
    H: Union["object", Callable],
    symbols: Optional[Sequence[str]] = None,
    zval: Optional[dict] = None,
    *,
    spinful: bool = True,
    kmesh: Union[int, tuple] = (4, 4, 4),
    kpts: Optional[np.ndarray] = None,
    kT: float = 0.02,
    gap_tol: float = 1e-3,
    n_occ: Optional[int] = None,
    eigenvalues: Optional[np.ndarray] = None,
) -> FermiResult:
    """Determine the Fermi level / VBM reference of a predicted Wannier H(R).

    Parameters
    ----------
    H : SparseHR | callable | None
        A ``SparseHR`` (uses ``.eigvals_grid``), or a callable ``k -> dense
        Hermitian H(k)`` (fractional k). Ignored if ``eigenvalues`` is given.
    symbols : list[str], optional
        Per-atom element symbols of the inference structure — used to count
        electrons. Required unless ``n_occ`` is passed.
    zval : dict, optional
        ``{element: z_valence}`` from :func:`zval_table_from_pseudo`. Required
        unless ``n_occ`` is passed.
    spinful : bool
        SOC / fully-relativistic model (default). ``n_occ = n_elec``. If False,
        ``n_occ = n_elec / 2`` (must be integer).
    kmesh, kpts : the fractional k-grid. Pass explicit ``kpts`` to override the
        Gamma-centred ``kmesh``.
    kT : Fermi smearing (eV) for the filling root-find.
    gap_tol : minimum CBM-VBM (eV) to call the system gapped.
    n_occ : int, optional
        Override the occupied-band count directly (e.g. for a downfolded model
        where the electron count within the window is known).
    eigenvalues : np.ndarray, optional
        Precomputed ``[nk, nbands]`` spectrum — skip diagonalisation entirely.

    Returns
    -------
    FermiResult
    """
    # ---- eigenvalues [nk, nbands] ----
    if eigenvalues is not None:
        eigs = np.asarray(eigenvalues, float)
        if eigs.ndim == 1:
            eigs = eigs[None, :]
        kused = np.asarray(kpts) if kpts is not None else np.zeros((len(eigs), 3))
    else:
        kused = np.asarray(kpts) if kpts is not None else _gamma_mesh(kmesh)
        if hasattr(H, "eigvals_grid"):
            eigs = np.asarray(H.eigvals_grid(kused), float)
        elif callable(H):
            eigs = np.array([np.linalg.eigvalsh(np.asarray(H(k)))
                             for k in kused], float)
        else:
            raise TypeError(
                "H must be a SparseHR, a callable k->H(k), or pass eigenvalues=")
    eigs = np.sort(eigs, axis=1)               # ascending per k
    nk, nbands = eigs.shape

    # ---- occupied count ----
    n_elec = float("nan")
    if n_occ is None:
        if symbols is None or zval is None:
            raise ValueError("pass either n_occ, or both symbols and zval")
        n_elec = count_valence_electrons(symbols, zval)
        raw = n_elec if spinful else n_elec / 2.0
        n_occ = int(round(raw))
        if abs(raw - n_occ) > 1e-6:
            warnings.warn(
                f"n_elec/2 = {raw} is not integer for a spinless model; "
                f"rounded to n_occ={n_occ}. Check the spin convention.")
    else:
        n_occ = int(n_occ)
    if not (1 <= n_occ < nbands):
        raise ValueError(
            f"n_occ={n_occ} is out of range for a {nbands}-band model. If the "
            f"Wannier model excludes semicore states (or is downfolded), pass an "
            f"explicit n_occ = electrons inside the modelled manifold.")

    # ---- fill for mu ----
    mu = _fill_mu(eigs, float(n_occ), kT)

    # ---- gap from the band-index boundary (independent of mu) ----
    vbm = float(eigs[:, n_occ - 1].max())
    cbm = float(eigs[:, n_occ].min())
    gap = cbm - vbm
    is_gapped = gap > gap_tol

    # small diagnostic: direct gap at a few fillings around the nominal one
    gap_scan = {}
    for m in range(max(1, n_occ - 2), min(nbands - 1, n_occ + 2) + 1):
        gap_scan[m] = float(eigs[:, m].min() - eigs[:, m - 1].max())

    if is_gapped:
        zero, reference = vbm, "VBM"
        e_fermi = mu                 # sits in the gap
    else:
        zero, reference = mu, "E_F"
        e_fermi = mu
        vbm = cbm = None
        gap = 0.0 if gap < gap_tol else gap

    return FermiResult(
        n_elec=n_elec, n_occ=n_occ, mu=mu, e_fermi=e_fermi,
        vbm=vbm, cbm=cbm, gap=max(gap, 0.0), is_gapped=is_gapped,
        reference=reference, zero=zero, eigenvalues=eigs - zero,
        kpts=kused, gap_scan=gap_scan,
    )
