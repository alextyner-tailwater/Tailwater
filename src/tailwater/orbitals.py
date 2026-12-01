"""Restrict a full-projection Wannier H(R) to a reduced orbital set.

When a head is fine-tuned on Wannier data that used a *reduced* projection
(e.g. ``W: d``, ``Se: p``), the head is still trained on the API's FULL-projection
backbone features — the reduced set is applied only as an orbital *selection* at
assembly time (see :mod:`tailwater.multi_finetune`: the backbone embedding uses
all 18 orbital flags, so the mask must NOT be fed back into the backbone; it is
overwritten only for the loss/assembly). The API therefore returns the FULL
orbital H(R). Selecting the same orbital sub-block from that output reproduces the
fine-tuning result **bit-identically** (verified 0.0 meV vs. the reduced assembly).

Workflow:
  * Stamp the reduced projections into the head checkpoint once:
    ``set_head_projections("HeadsFT.pth", {"W": ["d"], "Se": ["p"]})`` — or read
    them from your training .win with :func:`projections_from_win`.
  * :func:`tailwater.tw_api_call` with ``head_checkpoint=`` then reads that mask and
    restricts the returned H(R) automatically.
  * Or apply it by hand: ``restrict_orbitals(shr, symbols, {"W": ["d"], "Se": ["p"]})``.

Note on the Fermi level: a reduced (downfolded) model does NOT span all valence
electrons, so ``fermi_from_Hk`` cannot use ``sum(z_valence)`` — pass ``n_occ=``
(the filling of the retained manifold) explicitly. See :mod:`tailwater.fermi`.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .sparse import SparseHR

__all__ = [
    "default_projections_for_element",
    "model_projections",
    "restrict_orbitals",
    "projections_from_win",
    "set_head_projections",
    "get_head_projections",
]

# Spinor basis layout, identical to the server's slot map (structure_io for the
# 18-slot families, V4_API/v4_graph.SLOT_OFFSET/SLOT_COUNT for the enlarged one):
# s -> 2 channels at 0, p -> 6 at 2, d -> 10 at 8, then the V4 additions
# s' -> 2 at 18 and p' -> 6 at 20. The first 18 are the exact legacy prefix, so
# an 18-slot model is just the head of this table.
_OFF = {"s": 0, "p": 2, "d": 8, "s2": 18, "p2": 20}
_NUM = {"s": 2, "p": 6, "d": 10, "s2": 2, "p2": 6}
# How users are likely to spell the added shells.
_ALIAS = {"s'": "s2", "p'": "p2", "s’": "s2", "p’": "p2", "sp": "s2", "pp": "p2"}

# Elements the V4 model serves with the enlarged 26-slot basis. MUST match
# V4_API/v4_graph.DANGER_ELEMENTS — when in doubt prefer the server's own
# per-atom `active_projections` (meta.json), which is authoritative.
DANGER_ELEMENTS = frozenset({
    "Na", "Mg", "K", "Ca", "Co", "Ni", "Cu", "Zn",
    "Rh", "Pd", "Ag", "Cd", "Ir", "Pt", "Au", "Hg",
})


def _z(symbol: str) -> int:
    from pymatgen.core import Element
    return Element(str(symbol)).Z


def default_projections_for_element(symbol: str, enlarged: bool = False) -> List[str]:
    """The projection the API assigns by default (mirrors
    ``structure_io.default_projections_for_element``): H/He -> ``s``;
    Li..Ca (Z<=20) -> ``s,p``; Z>=21 -> ``s,p,d``. This is the FULL orbital set
    that the returned H(R) is built in, and the reference for the restriction.

    With ``enlarged=True`` (the V4 model's "enlarged" flag policy) a danger
    element additionally gets ``s2``/``p2`` — 26 slots instead of 18."""
    z = _z(symbol)
    if z <= 2:
        base = ["s"]
    elif z <= 20:
        base = ["s", "p"]
    else:
        base = ["s", "p", "d"]
    if enlarged and str(symbol) in DANGER_ELEMENTS:
        base = base + ["s2", "p2"]
    return base


# Elements whose single "s" function is the SEMICORE s in the training data; the current model gives them an extra
# s' (the valence s) when the atom sits among metals. MUST match V4_API/v4_graph.LACK_S_ELEMENTS.
LACK_S_ELEMENTS = frozenset({
    "Li", "Be", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru",
    "Cs", "Ba", "La", "Ho", "Lu", "Hf", "Ta", "W", "Re", "Os",
})
# Non-metals for the coordination rule (v4_graph.NONMETAL_ELEMENTS) and the neighbour shell (x shortest bond).
NONMETAL_ELEMENTS = frozenset({
    "H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Ge", "As", "Se", "Br", "Kr",
    "Sb", "Te", "I", "Xe", "At", "Rn",
})
METAL_NB_FACTOR = 1.2


def _as_structure(structure):
    if hasattr(structure, "get_all_neighbors"):
        return structure
    from pymatgen.io.ase import AseAtomsAdaptor
    return AseAtomsAdaptor.get_structure(structure)


def _metal_coordinated(st) -> List[bool]:
    """Per site: every neighbour within METAL_NB_FACTOR x the site's shortest bond is a metal (the model's
    "allmetal" rule: elementals and intermetallics keep s', oxides / nitrides / halides ... do not)."""
    out = []
    r = 4.0
    while True:
        nbs = st.get_all_neighbors(r)
        if all(len(n) for n in nbs) or r > 16:
            break
        r *= 1.5
    for nb in nbs:
        if not nb:
            out.append(False)
            continue
        dmin = min(n.nn_distance for n in nb)
        close = [n for n in nb if n.nn_distance <= METAL_NB_FACTOR * dmin + 1e-6]
        syms = {n.specie.symbol for n in close}
        out.append(bool(syms - NONMETAL_ELEMENTS) and not (syms & NONMETAL_ELEMENTS))
    return out


def model_projections(structure) -> List[List[str]]:
    """Per-site shells of the basis the current Tailwater model builds its H(R) in.

    Same rule as the server: the standard shells of
    :func:`default_projections_for_element`, plus ``s2`` + ``p2`` (s', p') on the
    Cu-type elements in :data:`DANGER_ELEMENTS` (always), plus ``s2`` on the
    :data:`LACK_S_ELEMENTS` (Mo, Nb, W, Fe, ...) when every nearest neighbour is a
    metal. For those elements the plain ``s`` is the semicore state and ``s2`` the
    valence s. Use it to write Wannier projections whose ``_hr.dat`` matches the
    model orbital for orbital (``tailwater.dft`` does).

        >>> model_projections(bcc_Mo)       # [['s', 'p', 'd', 's2']]
        >>> model_projections(MoO3)[0]      # ['s', 'p', 'd']  (anion-coordinated)

    Accepts a pymatgen Structure or an ASE Atoms.
    """
    st = _as_structure(structure)
    syms = [site.specie.symbol for site in st]
    metal = _metal_coordinated(st) if any(s in LACK_S_ELEMENTS for s in syms) else [False] * len(syms)
    out = []
    for sym, ok in zip(syms, metal):
        base = default_projections_for_element(sym)
        if sym in DANGER_ELEMENTS:
            base = base + ["s2", "p2"]
        elif sym in LACK_S_ELEMENTS and ok:
            base = base + ["s2"]
        out.append(base)
    return out


def _canon(shell: str) -> str:
    sh = str(shell).strip().lower()
    return _ALIAS.get(sh, sh)


def _pos(shells: Sequence[str]) -> List[int]:
    """The basis channel indices spanned by a list of shell labels."""
    out: List[int] = []
    for sh in shells:
        c = _canon(sh)
        if c not in _OFF:
            raise ValueError(
                f"unknown shell label {sh!r}; expected s/p/d or the V4 additions "
                f"s2/p2 (also spelled s'/p')")
        out += list(range(_OFF[c], _OFF[c] + _NUM[c]))
    return sorted(out)


# Back-compat alias: this was the 18-slot-only spelling.
_pos18 = _pos


def restrict_orbitals(
    shr: SparseHR,
    symbols: Sequence[str],
    keep_projections: Dict[str, Sequence[str]],
    full_projections: Optional[Dict[str, Sequence[str]]] = None,
    active_projections: Optional[Sequence[dict]] = None,
) -> SparseHR:
    """Select a reduced orbital sub-block of a full-projection ``SparseHR``.

    Parameters
    ----------
    shr : SparseHR
        The full-orbital H(R) returned by the API (built with the default
        per-element projection).
    symbols : list[str]
        Per-atom element symbols of the inference structure, in the SAME order as
        sent to the API (i.e. the structure's atom order). Used to reconstruct the
        Wannier-index -> (atom, orbital) map.
    keep_projections : {element: [shells]}
        The orbitals to KEEP, per element (e.g. ``{"W": ["d"], "Se": ["p"]}`` —
        your training projection). Must be a subset of ``full_projections``.
    full_projections : {element: [shells]}, optional
        The projection the API used to build ``shr``. Defaults to
        :func:`default_projections_for_element` per element — which is what the
        server actually uses, so you normally omit this.
    active_projections : list[{"element": str, "slots": [int]}], optional
        The server's own per-atom slot listing, as carried in the response
        ``meta.json`` for the V4 (26-slot) family. When given it is authoritative
        and nothing is inferred. Omit it and the basis width is deduced from
        ``shr.num_wann`` (18-slot first, then the enlarged V4 layout).

    Returns
    -------
    SparseHR
        A new model over the kept orbitals only (on-site diagonal, geometry, and
        every hop whose BOTH endpoints survive). Bit-identical to Wannierising in
        the reduced basis directly.
    """
    def _build(enlarged: bool):
        """-> (keep_idx, width) for a given assumption about the served basis."""
        idx: List[int] = []
        w = 0
        for i, sym in enumerate(symbols):
            sym = str(sym)
            if active_projections is not None:
                fp = sorted(int(s) for s in active_projections[i]["slots"])
            else:
                full = ((full_projections or {}).get(sym)
                        or default_projections_for_element(sym, enlarged=enlarged))
                fp = _pos(full)
            keep = keep_projections.get(sym)
            if keep is None:
                raise KeyError(
                    f"keep_projections has no entry for element {sym!r} "
                    f"(present: {sorted(keep_projections)})")
            kp = set(_pos(keep))
            if not kp.issubset(fp):
                raise ValueError(
                    f"keep shells {list(keep)} for {sym} are not within the served "
                    f"projection (slots {fp}) — cannot keep an orbital the API did "
                    f"not build.")
            for p in fp:
                if p in kp:
                    idx.append(w)
                w += 1
        return idx, w

    # The served basis is 18 slots per atom for V1/V2 and 26 for V4 danger
    # elements. Rather than make the caller declare which model produced `shr`,
    # reconstruct under the legacy assumption and retry enlarged if the width
    # disagrees. `active_projections` (from the response meta.json) short-circuits
    # both, since it is what the server actually served.
    infer = active_projections is None and not full_projections
    try:
        keep_idx, w = _build(enlarged=False)
        legacy_err = None
    except ValueError as exc:            # e.g. keeping s'/p' the 18-slot table lacks
        keep_idx, w, legacy_err = [], -1, exc
    if infer and w != shr.num_wann:
        try:
            alt_idx, alt_w = _build(enlarged=True)
        except ValueError:
            alt_idx, alt_w = [], -1
        if alt_w == shr.num_wann:
            keep_idx, w, legacy_err = alt_idx, alt_w, None
    if legacy_err is not None:
        raise legacy_err
    if w != shr.num_wann:
        raise ValueError(
            f"orbital bookkeeping mismatch: reconstructed {w} Wannier functions "
            f"from symbols + full projections, but shr.num_wann={shr.num_wann}. "
            f"Ensure `symbols` matches the structure sent to the API (same order) "
            f"and `full_projections` matches what the server built. For a V4 "
            f"(26-slot) model, pass active_projections=meta['active_projections'] "
            f"from the response bundle.")

    keep_idx = np.asarray(keep_idx, dtype=np.int64)
    newidx = np.full(shr.num_wann, -1, dtype=np.int64)
    newidx[keep_idx] = np.arange(keep_idx.size)

    m = (newidx[shr.rows] >= 0) & (newidx[shr.cols] >= 0)
    positions = None if shr.positions is None else shr.positions[keep_idx]
    return SparseHR(
        num_wann=keep_idx.size,
        on_site=shr.on_site[keep_idx],
        rows=newidx[shr.rows[m]],
        cols=newidx[shr.cols[m]],
        Rs=shr.Rs[m],
        vals=shr.vals[m],
        cell=shr.cell,
        positions=positions,
    )


def projections_from_win(win_path: str) -> Dict[str, List[str]]:
    """Parse ``{element: [shells]}`` from a Wannier90 .win projections block.

    Reads the ``begin_projections`` / ``end_projections`` lines, e.g.
    ``W: d`` / ``Se: p`` -> ``{"W": ["d"], "Se": ["p"]}``. Handy for stamping the
    exact training projection into a head via :func:`set_head_projections`.
    """
    proj: Dict[str, List[str]] = {}
    inside = False
    with open(win_path, "r") as fh:
        for line in fh:
            s = line.strip()
            low = s.lower()
            if low.startswith("begin") and "projections" in low:
                inside = True
                continue
            if low.startswith("end") and "projections" in low:
                break
            if inside and ":" in s:
                sym, orbs = s.replace(" ", "").split(":", 1)
                proj[sym] = [o for o in orbs.split(",") if o]
    if not proj:
        raise ValueError(f"no projections block found in {win_path!r}")
    return proj


def active_projections_from_win(win_path: str, num_wann: Optional[int] = None,
                                enlarged: bool = False) -> List[dict]:
    """Per-atom slot listing from a ``.win`` — the same shape the API's
    ``meta.json`` carries as ``active_projections``.

    The server only writes ``active_projections`` for the V4 family, so a V2.0
    response (or anything produced before that field existed) has no slot
    metadata at all — and without it the orbital-resolved DOS cannot name a
    species, silently grouping everything under ``"?"``. The ``.win`` the API
    returns alongside every result does carry it: the atoms block gives the
    per-atom element order and the projections block the shells per element.

        >>> local_dos("wannier90_hr.npz", by="species",
        ...           active_projections=active_projections_from_win("input.win"))

    ``num_wann``, when given, is checked against the total slot count so a
    mismatched pair (a ``.win`` from a different call, or a reduced-projection
    model) is refused rather than mislabelled.
    """
    from .multi_finetune import structure_from_win

    symbols = [str(site.specie) for site in structure_from_win(win_path)]
    try:
        proj = projections_from_win(win_path)
    except ValueError:
        proj = {}                       # no block: fall back to the full basis
    out: List[dict] = []
    for sym in symbols:
        shells = proj.get(sym) or default_projections_for_element(sym, enlarged=enlarged)
        out.append({"element": sym, "slots": _pos(shells)})
    total = sum(len(e["slots"]) for e in out)
    if num_wann is not None and total != int(num_wann):
        raise ValueError(
            f"{win_path!r} describes {total} orbitals ({len(symbols)} atoms) but the "
            f"model has {num_wann}. Pass the .win from the SAME request; if the model "
            f"uses the enlarged V4 basis, pass enlarged=True.")
    return out


def set_head_projections(head_path: str, projections: Dict[str, Sequence[str]],
                         out_path: Optional[str] = None) -> str:
    """Stamp ``active_projections`` into a HeadsOnly head checkpoint.

    Adds the reduced per-element projection dict to the checkpoint so that
    :func:`tailwater.tw_api_call` (``head_checkpoint=``) restricts the returned
    H(R) automatically. Writes back in place unless ``out_path`` is given.
    """
    import torch
    ck = torch.load(head_path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise TypeError(
            "head checkpoint is not a dict — save it via "
            "tailwater.save_heads_only_checkpoint so metadata can be attached.")
    ck["active_projections"] = {str(k): list(v) for k, v in projections.items()}
    dest = out_path or head_path
    torch.save(ck, dest)
    return dest


def get_head_projections(head_path: str) -> Optional[Dict[str, List[str]]]:
    """Return the ``active_projections`` stored in a head checkpoint, or None."""
    import torch
    try:
        ck = torch.load(head_path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    if isinstance(ck, dict) and isinstance(ck.get("active_projections"), dict):
        return {str(k): list(v) for k, v in ck["active_projections"].items()}
    return None
