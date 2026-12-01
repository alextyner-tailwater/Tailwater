"""Multi-material heads-only fine-tuning against user-supplied Wannier targets.

``subspace_projection`` (in ``finetune_heads.py``) fine-tunes the
heads on a single material using the *API's own* full-model output as
a self-distillation target. This module covers the complementary
workflow: fine-tune the heads on a **set** of materials where the
ground-truth Hamiltonians come from the **user's own** Wannier
calculations.

Workflow
--------

For each material in the user's set:

1. The user calls the API once to get the backbone embedding
   (``embed_path``, the ``.pt`` produced by
   ``/upload_structure_and_download_embeddings/``).
2. The user has a target Wannier Hamiltonian — a sparse
   ``wannier90_hr.npz`` (the API's default output), an ``_hr.dat``, or
   an ``_hr.hdf5`` file — and knows which spatial orbitals were
   projected per atom (e.g. ``[["s", "pz", "px", "py"]]`` for an
   atom with only s+p orbitals, vs. the full
   ``[["s", "pz", "px", "py", "dz2", "dxz", "dyz", "dx2-y2", "dxy"]]``
   for s+p+d).
3. Call :func:`prepare_finetune_target` once per material to merge
   the API embedding with the user-hr-derived targets into a single
   PyG ``Data``-with-targets object (cached as a ``.pt`` for
   reuse).
4. Call :func:`finetune_heads_multi` on the list of prepared targets
   (plus an optional held-out validation set) to fine-tune the heads.
   Loss is masked outside the user-specified energy window per
   material, exactly like ``subspace_projection``.

The user's hr-models need NOT have the full 18 orbitals per atom —
each atom can carry an arbitrary subset of
``{s, pz, px, py, dz2, dxz, dyz, dx2-y2, dxy}``. The active mask
(stored in ``gdata.node_features[:, 109:127]``) tells the loss which
orbital pairs to score; everything outside is zero-masked.

After training the function writes a ``HeadsFT_multi_final.pth``
checkpoint that can be loaded into :class:`tailwater.HeadsOnly` for
inference on new materials — pass it as the ``heads_checkpoint``
argument of any forward-pass workflow.
"""

import os
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import tbmodels

from .constants import NeighBrs, NUM_ELEMENTS
from .heads_only_model import load_heads_only_checkpoint
from .subspace_utils import (
    Subspace_EigLoss,
    Subspace_H_MSE_Loss,
    Eigenvalue_Only_Loss,
    construct_Hk_vectorized_subspace,
    _build_full_orbital_mapping,
    resolve_R_table,
)
from .finetune_heads import (_DEFAULT_HEADS_CHECKPOINT, _build_kgrid,
                             data_family_of, default_heads_checkpoint_for)


# ---------------------------------------------------------------------
# Orbital basis: spatial label → spatial index
# ---------------------------------------------------------------------
# Same convention as the rest of the package:
#     orbital_index = spatial_index * 2 + spin_index
# Indices 0-8 are the legacy 18-slot basis (s, p, d). Indices 9-12 are V4's
# added valence shells s'/p' (slots 18-25), which exist only for the model's
# danger elements — the legacy 18 are the exact prefix, so an 18-slot dataset
# simply never mentions the primed labels.
SPATIAL_LABEL_TO_INDEX: Dict[str, int] = {
    "s":      0,
    "pz":     1,
    "px":     2,
    "py":     3,
    "dz2":    4,
    "dxz":    5,
    "dyz":    6,
    "dx2-y2": 7,
    "dxy":    8,
    "s2":     9,
    "pz2":   10,
    "px2":   11,
    "py2":   12,
}

# Basis widths this module understands (spinful slots per atom).
LEGACY_WANN = 18
WANN_DIM_V4 = 26
SUPPORTED_BASIS_SIZES = (LEGACY_WANN, WANN_DIM_V4)

# Wannier90 shell → ordered list of spatial-orbital labels in the
# canonical 18-basis order. Matches the row-major iteration order
# `process_win` uses on the server side, so the compact orbital
# indices in the user's hr-file line up with the (atom, orbital_in_18)
# slots we read out below.
# Shell GROUPS expand to their spatial members; INDIVIDUAL spatial labels
# (pz, dxz, ...) are also accepted and pass through unchanged — needed for
# reduced-projection datasets (e.g. graphene-family `C: pz`).
_SHELL_TO_SPATIAL: Dict[str, List[str]] = {
    **{lab: [lab] for lab in SPATIAL_LABEL_TO_INDEX},
    "s": ["s"],
    "p": ["pz", "px", "py"],
    "d": ["dz2", "dxz", "dyz", "dx2-y2", "dxy"],
    # V4's added shells. "s'"/"p'" are accepted spellings of s2/p2.
    "s2": ["s2"],
    "p2": ["pz2", "px2", "py2"],
    "s'": ["s2"],
    "p'": ["pz2", "px2", "py2"],
}

# Compact-orbital count per atom → canonical Wannier shell combination.
# Every standard Wannier projection produces an unambiguous count
# (s↑↓=2, p↑↓=6, d↑↓=10), so the per-atom orbital count in an hr-file
# uniquely identifies its shell set. Used as the fallback when the
# .win's projection block doesn't agree with the hr-file structure
# (e.g. the user keeps the API-style full-projection .win in the
# directory but the hr was Wannierized with a restricted projection).
_COUNT_TO_SHELLS: Dict[int, List[str]] = {
    2:  ["s"],
    6:  ["p"],
    10: ["d"],
    8:  ["s", "p"],
    12: ["s", "d"],
    16: ["p", "d"],
    18: ["s", "p", "d"],
}

# Enlarged (V4) per-atom counts. Only 26 (s+p+d+s'+p') is unambiguous: a count
# like 16 reads as p+d in the legacy basis and as s+p+s'+p' in the enlarged one,
# and an hr-file alone cannot say which. Ambiguous counts therefore stay OUT of
# this table — inferring one would silently mislabel the orbitals, the exact
# failure this module must not have. Callers hitting one must pass
# `active_orbitals` explicitly.
_COUNT_TO_SHELLS_V4: Dict[int, List[str]] = {
    **_COUNT_TO_SHELLS,
    26: ["s", "p", "d", "s2", "p2"],
}
_AMBIGUOUS_V4_COUNTS = {10, 16, 24}


# ---------------------------------------------------------------------
# Wannier90 .win parsing  (mirrors structure_io.process_win)
# ---------------------------------------------------------------------
_L_TO_SHELL = {0: "s", 1: "p", 2: "d"}
_MR_LABELS = {1: ["pz", "px", "py"], 2: ["dz2", "dxz", "dyz", "dx2-y2", "dxy"]}
_SECOND_SHELL = {"s": "s2", "p": "p2"}


def _win_block(win_path: str, name: str) -> List[str]:
    """Lines of a ``begin <name>`` ... ``end <name>`` block (``begin_<name>`` spelling and comments accepted)."""
    out: List[str] = []
    inside = False
    with open(win_path, "r") as f:
        for raw in f:
            line = raw.split("!", 1)[0].split("#", 1)[0].strip()
            low = " ".join(line.lower().replace("_", " ").split())
            if low == f"begin {name}":
                inside = True
                continue
            if low == f"end {name}":
                break
            if inside and line:
                out.append(line)
    return out


def _parse_projection_line(ln: str, win_path: str = "") -> Tuple[Tuple[str, object], List[str]]:
    """One Wannier90 projection line -> ((kind, site), shells).

    kind is "el" (an element symbol), "f" (fractional position) or "c" (Cartesian, Å). Shells use the Tailwater
    labels: s, p, d, s2, p2 or single spatial orbitals (pz, dxy, ...). Accepts ``Mo: s, p, d``, ``Mo: s;p;d``,
    ``f=0,0,0:l=0;l=1;l=2``, ``l=1,mr=1`` and the radial field ``:r=2``, which marks the s'/p' shells."""
    fields = [x.strip() for x in ln.split(":")]
    if len(fields) < 2:
        raise ValueError(f"Malformed projection line in {win_path!r}: {ln!r}. Expected `site: shells`.")
    site = fields[0].replace(" ", "")
    low = site.lower()
    if low.startswith("f=") or low.startswith("c="):
        xyz = [float(x) for x in site[2:].split(",")]
        if len(xyz) != 3:
            raise ValueError(f"Bad site position in {win_path!r}: {ln!r}")
        target = (low[0], np.array(xyz, dtype=float))
    else:
        target = ("el", site)
    radial = 1
    for extra in fields[2:]:
        e = extra.replace(" ", "").lower()
        if e.startswith("r="):
            radial = int(e[2:])
    shells: List[str] = []
    for piece in [x for x in fields[1].replace(" ", "").split(";") if x]:
        if piece.lower().startswith("l="):
            kv = {}
            for tok in piece.split(","):
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv.setdefault(k.lower(), []).append(v)
                elif kv.get("mr") is not None:
                    kv["mr"].append(tok)
            l = int(kv["l"][0])
            if l not in _L_TO_SHELL:
                raise ValueError(f"Unsupported projection l={l} in {win_path!r} ({ln!r}); Tailwater uses s, p and d.")
            if "mr" in kv and l > 0:
                labs = [_MR_LABELS[l][int(m) - 1] for m in kv["mr"]]
                if radial >= 2:
                    raise ValueError(f"Single orbitals with r>=2 are not supported ({ln!r} in {win_path!r}).")
                shells.extend(labs)
            else:
                shells.append(_L_TO_SHELL[l])
        else:
            shells.extend(x for x in piece.split(",") if x)
    for sh in shells:
        if sh not in _SHELL_TO_SPATIAL:
            raise ValueError(f"Unknown shell label {sh!r} in {win_path!r} ({ln!r}). "
                             f"Supported: {sorted(_SHELL_TO_SPATIAL)} or l=0/1/2.")
    if radial >= 2:
        if any(sh not in ("s", "p", "s2", "p2") for sh in shells):
            raise ValueError(f"r>=2 is only supported for the s'/p' shells ({ln!r} in {win_path!r}).")
        shells = [_SECOND_SHELL.get(sh, sh) for sh in shells]
    shells = [{"s'": "s2", "p'": "p2"}.get(sh, sh) for sh in shells]
    return target, shells


def _append_shells(have: List[str], new: List[str]) -> List[str]:
    """A repeated s / p on the same atom is its s' / p' (the model's extra shells)."""
    out = list(have)
    for sh in new:
        if sh in _SECOND_SHELL and sh in out:
            sh = _SECOND_SHELL[sh]
        if sh in out:
            raise ValueError(f"shell {sh!r} listed twice for one atom")
        out.append(sh)
    return out


def parse_win_projections(win_path: str) -> Dict[str, List[str]]:
    """Parse the projections block of a .win file into ``{element: [shells]}``.

    Element lines only (``Bi: s, p, d`` / ``Se: s;p``, also ``l=`` syntax and a second ``r=2`` line for s'/p').
    Example:

        Bi : s, p, d
        Se : s, p

    becomes ``{"Bi": ["s", "p", "d"], "Se": ["s", "p"]}``. A block written per site (``f=...`` / ``c=...``
    lines, as :func:`tailwater.dft.write_wannier_inputs` writes it) has no per-element answer: use
    :func:`parse_win_site_projections`.
    """
    lines = _win_block(win_path, "projections")
    if not lines:
        raise ValueError(
            f"No projections block found in {win_path!r}. Expected lines "
            f"between `begin projections` and `end projections`."
        )
    out: Dict[str, List[str]] = {}
    for ln in lines:
        (kind, site), shells = _parse_projection_line(ln, win_path)
        if kind != "el":
            raise ValueError(f"{win_path!r} lists projections per site ({ln!r}); use parse_win_site_projections.")
        out[site] = _append_shells(out.get(site, []), shells)
    return out


def parse_win_site_projections(win_path: str) -> List[List[str]]:
    """Per-atom shells, in .win atom order, from element lines and/or per-site ``f=`` / ``c=`` lines.

    Lines for the same atom accumulate in order; a second s or p (or one with ``r=2``) is that atom's s' / p'.
    Element lines repeated for an element with several atoms are refused: Wannier90 then orders the functions
    line by line, not atom by atom, and the hr-file's per-atom blocks would be split."""
    lines = _win_block(win_path, "projections")
    if not lines:
        raise ValueError(f"No projections block found in {win_path!r}.")
    atoms = parse_win_atoms(win_path)
    lat = parse_win_lattice(win_path)
    cart = np.array([p for _, p in atoms], dtype=float)
    frac = cart @ np.linalg.inv(lat)
    per: List[List[str]] = [[] for _ in atoms]
    el_lines: Dict[str, int] = {}
    for ln in lines:
        (kind, site), shells = _parse_projection_line(ln, win_path)
        if kind == "el":
            idx = [i for i, (sym, _) in enumerate(atoms) if sym == site]
            if not idx:
                continue
            el_lines[site] = el_lines.get(site, 0) + 1
            if el_lines[site] > 1 and len(idx) > 1:
                raise ValueError(
                    f"{win_path!r}: element {site!r} has {len(idx)} atoms and more than one projection line. "
                    f"Wannier90 orders those functions line by line, so each atom's orbitals are not contiguous; "
                    f"write one line per site (f=x,y,z:...) instead, as tailwater.dft.write_wannier_inputs does.")
        elif kind == "f":
            d = frac - site[None, :]
            d -= np.round(d)
            idx = [int(i) for i in np.where(np.linalg.norm(d @ lat, axis=1) < 1e-3)[0]]
        else:
            idx = [int(i) for i in np.where(np.linalg.norm(cart - site[None, :], axis=1) < 1e-3)[0]]
        if not idx:
            raise ValueError(f"{win_path!r}: projection line {ln!r} matches no atom.")
        for i in idx:
            try:
                per[i] = _append_shells(per[i], shells)
            except ValueError as exc:
                raise ValueError(f"{win_path!r}, atom {i} ({atoms[i][0]}): {exc}") from None
    for i, sh in enumerate(per):
        if not sh:
            raise ValueError(
                f"Atom {atoms[i][0]!r} (#{i}) in {win_path!r} has no projection. Add it (e.g. "
                f"`{atoms[i][0]}: s, p, d`) or remove the atom.")
    return per


def parse_win_fermi_energy(win_path: str) -> Optional[float]:
    """Read the ``fermi_energy`` keyword from a Wannier90 .win file.

    Wannier90 accepts the keyword in several whitespace / punctuation
    variants — ``fermi_energy = 1.234``, ``fermi_energy 1.234``,
    ``fermi_energy: 1.234``, all case-insensitive. This helper handles
    all of them and returns the numeric value (in eV).

    Returns
    -------
    float or None
        The parsed Fermi energy in eV, or ``None`` if the keyword is
        not present in the file. Lines inside ``begin ... end`` blocks
        and comment lines (starting with ``!`` or ``#``) are ignored.
    """
    import re
    if not os.path.isfile(win_path):
        raise FileNotFoundError(f"win_path does not point to a file: {win_path!r}")

    # Strip comments + skip block bodies — fermi_energy is always a
    # top-level keyword, never inside an explicit begin/end block.
    in_block = False
    with open(win_path, "r") as f:
        for raw in f:
            line = raw.split("!", 1)[0].split("#", 1)[0].strip()
            if not line:
                continue
            low = line.lower()
            if low.startswith("begin"):
                in_block = True; continue
            if low.startswith("end"):
                in_block = False; continue
            if in_block:
                continue
            if low.startswith("fermi_energy"):
                # Strip the keyword and any =/: separator, then grab the
                # first floating-point token.
                rest = line[len("fermi_energy"):].lstrip()
                rest = rest.lstrip(":").lstrip("=").strip()
                m = re.match(r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)", rest)
                if m is None:
                    # Template placeholder like `fermi_energy = efermi` —
                    # treat as "absent" so calling code can default to
                    # no shift, rather than failing outright.
                    import warnings as _w
                    _w.warn(
                        f"`fermi_energy` keyword in {win_path!r} is not a "
                        f"numeric value ({line!r}). Treating as absent; "
                        f"no Fermi shift will be applied for this material.",
                        RuntimeWarning,
                    )
                    return None
                return float(m.group(1))
    return None


def parse_win_atoms(win_path: str) -> List[Tuple[str, List[float]]]:
    """Parse the ``atoms_cart`` (or ``atoms_frac``) block.

    Returns ``[(element_symbol, [x, y, z]), ...]`` in Å Cartesian, in the
    order the atoms appear in the file. This is the same order the compact
    orbital indices follow in the user's hr-file.
    """
    BOHR_TO_ANG = 0.529177210903
    atoms: List[Tuple[str, List[float]]] = []
    lines = _win_block(win_path, "atoms cart")
    frac = False
    if not lines:
        lines = _win_block(win_path, "atoms frac")
        frac = bool(lines)
    factor = 1.0
    for line in lines:
        low = line.lower()
        if low in ("angstrom", "ang"):
            factor = 1.0; continue
        if low == "bohr":
            factor = BOHR_TO_ANG; continue
        parts = line.split()
        if len(parts) >= 4:
            sym = "".join(c for c in parts[0] if c.isalpha())
            atoms.append((sym[:1].upper() + sym[1:].lower(), [float(x) for x in parts[1:4]]))
    if not atoms:
        raise ValueError(
            f"No atoms_cart / atoms_frac block found in {win_path!r}."
        )
    if frac:
        lat = parse_win_lattice(win_path)
        atoms = [(sym, list(np.asarray(f) @ lat)) for sym, f in atoms]
    else:
        atoms = [(sym, [x * factor for x in p]) for sym, p in atoms]
    return atoms


def parse_win_lattice(win_path: str) -> np.ndarray:
    """Parse the ``begin unit_cell_cart / end unit_cell_cart`` block.

    Returns the 3×3 lattice matrix (rows = lattice vectors, Å) from a
    Wannier90 .win file. The optional units line (``Angstrom`` /
    ``Bohr``) is recognised and converted to Å — Wannier90's default
    is Bohr but the convention in Tailwater throughout is Å, so this
    function always returns Å.

    Raises
    ------
    ValueError
        On a missing or malformed ``unit_cell_cart`` block.
    """
    if not os.path.isfile(win_path):
        raise FileNotFoundError(f"win_path does not point to a file: {win_path!r}")
    BOHR_TO_ANG = 0.529177210903
    factor = 1.0
    vectors: List[List[float]] = []
    inside = False
    with open(win_path, "r") as f:
        for raw in f:
            line = raw.split("!", 1)[0].split("#", 1)[0].strip()
            if not line:
                continue
            low = line.lower()
            if low.startswith("begin unit_cell_cart"):
                inside = True; continue
            if low.startswith("end unit_cell_cart"):
                break
            if not inside:
                continue
            if low in ("angstrom", "ang"):
                factor = 1.0; continue
            if low == "bohr":
                factor = BOHR_TO_ANG; continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    vectors.append([float(x) for x in parts[-3:]])
                except ValueError:
                    pass
    if len(vectors) != 3:
        raise ValueError(
            f"Expected 3 lattice vectors in {win_path!r}, got {len(vectors)}."
        )
    return np.array(vectors, dtype=float) * factor


def structure_from_win(win_path: str):
    """Build a :class:`pymatgen.core.structure.Structure` from a .win file.

    Useful when the user wants to hand the structure back to the API
    (e.g. via :func:`tw_api_call`) without keeping a separate
    ``Structure.cif`` per material.

    Args
    ----
    win_path : str
        Path to a Wannier90 .win file with ``begin atoms_cart`` and
        ``begin unit_cell_cart`` blocks.

    Returns
    -------
    pymatgen.Structure
        Constructed from the parsed atoms (Cartesian coordinates) and
        the parsed lattice (Å). Element order is preserved exactly as
        in the .win file.
    """
    try:
        from pymatgen.core.structure import Structure
        from pymatgen.core.lattice   import Lattice
    except ImportError as exc:
        raise ImportError(
            "structure_from_win requires pymatgen: `pip install pymatgen`."
        ) from exc
    atoms_list = parse_win_atoms(win_path)
    lattice    = parse_win_lattice(win_path)
    species    = [sym for sym, _ in atoms_list]
    coords     = [pos for _, pos in atoms_list]
    return Structure(
        Lattice(lattice), species, coords, coords_are_cartesian=True,
    )


def active_orbitals_from_win(win_path: str) -> List[List[str]]:
    """Per-atom list of spatial-orbital labels for the 18-basis active mask.

    Combines :func:`parse_win_projections` and :func:`parse_win_atoms`,
    walking the atoms in .win order and expanding each shell label
    (``"s" / "p" / "d"``) into the canonical Tailwater spatial-orbital
    sequence (``["s"]`` / ``["pz", "px", "py"]`` / ``["dz2", "dxz",
    "dyz", "dx2-y2", "dxy"]``). Order matters: it determines the
    compact-orbital → ``(atom, orbital_in_18)`` mapping used by
    :func:`build_edge_targets_from_hr`.

    Returns
    -------
    list of list of str
        ``out[a]`` is the spatial-orbital list for atom ``a``,
        suitable as the ``active_orbitals`` argument to
        :func:`prepare_finetune_target` /
        :func:`build_active_mask` / :func:`build_edge_targets_from_hr`.
    """
    out: List[List[str]] = []
    for shells in parse_win_site_projections(win_path):
        spatial: List[str] = []
        for sh in shells:
            spatial.extend(_SHELL_TO_SPATIAL[sh])
        out.append(spatial)
    return out


def _hr_atom_block_sizes(hr_model, pos_tol: float = 1e-6) -> List[int]:
    """Per-atom orbital counts of an hr-file, grouping consecutive orbitals at the same position."""
    pos = np.asarray(hr_model.pos)
    if len(pos) == 0:
        return []
    sizes = [1]
    for i in range(1, len(pos)):
        if np.linalg.norm(pos[i] - pos[i - 1]) <= pos_tol:
            sizes[-1] += 1
        else:
            sizes.append(1)
    return sizes


def active_orbitals_from_graph(gdata, hr_model=None) -> Optional[List[List[str]]]:
    """Per-atom spatial-orbital labels from the embedding graph's own orbital flags (the server's layout).

    The API marks every slot the model predicts for each atom in ``node_features[:, 109:109+norb]``; a target computed
    by the same API (or Wannierized with the same projections, extra shells included -- e.g. s+p+d+s' on Mo, all
    26 slots on Cu) has exactly that layout. Returns None when ``hr_model`` is given and any atom's orbital count
    differs from the flagged count (a restricted DFT projection), so callers can fall back to other inference."""
    norb = int(gdata.node_features.shape[1]) - NUM_ELEMENTS
    if norb not in SUPPORTED_BASIS_SIZES:
        return None
    flags = np.asarray(gdata.node_features[:, NUM_ELEMENTS:NUM_ELEMENTS + norb].detach().cpu().numpy()
                       if hasattr(gdata.node_features, "detach") else gdata.node_features[:, NUM_ELEMENTS:])
    inv = {v: k for k, v in SPATIAL_LABEL_TO_INDEX.items()}
    out = [[inv[i] for i in range(norb // 2) if flags[a, 2 * i] > 0.5] for a in range(flags.shape[0])]
    if hr_model is not None:
        sizes = _hr_atom_block_sizes(hr_model)
        if sizes != [2 * len(o) for o in out]:
            return None
    return out


def infer_active_orbitals_from_hr(
    hr_model: tbmodels.Model,
    *,
    pos_tol: float = 1e-6,
    norb: int = LEGACY_WANN,
) -> List[List[str]]:
    """Derive per-atom active-orbital labels from the hr-file alone.

    The per-orbital positions in ``hr_model.pos`` group the compact
    orbitals into atom blocks. Within each block, the number of compact
    orbitals uniquely identifies the Wannier shell set (2 = s,
    6 = p, 10 = d, 8 = s+p, 12 = s+d, 16 = p+d, 18 = s+p+d) — the
    standard combinations every Wannier projection produces.

    This is the canonical fallback when the ``.win`` file in a
    customer's directory does not match the actual orbital layout of
    the hr-file (e.g. the user keeps the API-style full-projection
    ``.win`` next to a Wannierization that used a restricted
    projection like ``W: d`` / ``Se: p``). The .win-derived layout
    would imply 18 slots per atom, while the hr-file's per-atom count
    is smaller — :func:`prepare_finetune_target` detects the mismatch
    and falls back to this function.

    Args
    ----
    hr_model : tbmodels.Model
        Loaded user Hamiltonian (e.g. via
        ``tbmodels.Model.from_wannier_files(...)``).
    pos_tol : float, default 1e-6
        Position tolerance for grouping orbitals into atom blocks.

    Returns
    -------
    list of list of str
        Same format as :func:`active_orbitals_from_win` — one
        spatial-orbital list per atom in compact-index order.

    Raises
    ------
    ValueError
        If an atom block has a non-canonical compact count (i.e. not
        in ``{2, 6, 8, 10, 12, 16, 18}``). Surfaces malformed
        hr-files or unusual Wannier setups; the user can pass
        ``active_orbitals`` explicitly to override.
    """
    pos = np.asarray(hr_model.pos)
    n   = int(pos.shape[0])
    if n == 0:
        return []
    # Group consecutive orbitals by position. tbmodels emits orbitals
    # in row-major (atom, shell, suborb) order, so atoms are contiguous.
    blocks: List[List[int]] = [[0]]
    for i in range(1, n):
        if np.linalg.norm(pos[i] - pos[blocks[-1][-1]]) <= pos_tol:
            blocks[-1].append(i)
        else:
            blocks.append([i])

    table = _COUNT_TO_SHELLS_V4 if int(norb) == WANN_DIM_V4 else _COUNT_TO_SHELLS
    out: List[List[str]] = []
    for block in blocks:
        count = len(block)
        if int(norb) == WANN_DIM_V4 and count in _AMBIGUOUS_V4_COUNTS:
            raise ValueError(
                f"Atom block of size {count} is ambiguous in the enlarged "
                f"(26-slot) basis: it reads as "
                f"{_COUNT_TO_SHELLS.get(count)} in the legacy basis and could "
                f"equally be a primed combination (e.g. 16 = s+p+s'+p'). The "
                f"hr-file alone cannot distinguish them, so pass "
                f"`active_orbitals` explicitly to `prepare_finetune_target` "
                f"(or keep a .win whose projections block matches the file)."
            )
        if count not in table:
            raise ValueError(
                f"Atom block of size {count} cannot be mapped to a standard "
                f"Wannier shell combination. Supported per-atom compact "
                f"counts are: {sorted(table)} "
                f"(s↑↓=2, p↑↓=6, d↑↓=10, and their canonical sums; the V4 "
                f"enlarged basis adds s'↑↓=2, p'↑↓=6 -> 26). "
                f"If your model uses a non-standard projection, pass "
                f"`active_orbitals` explicitly to `prepare_finetune_target`."
            )
        spatial: List[str] = []
        for sh in table[count]:
            spatial.extend(_SHELL_TO_SPATIAL[sh])
        out.append(spatial)
    return out


# ---------------------------------------------------------------------
# Active-orbital mask construction
# ---------------------------------------------------------------------
def build_active_mask(active_orbitals: Sequence[Sequence[str]],
                      norb: int = LEGACY_WANN) -> np.ndarray:
    """Convert per-atom spatial-orbital lists into the orbital-flag active mask.

    Args
    ----
    active_orbitals : sequence of (sequence of str)
        ``active_orbitals[a]`` lists the spatial orbital labels
        present on atom ``a`` (subset of
        ``{"s", "pz", "px", "py", "dz2", "dxz", "dyz", "dx2-y2", "dxy"}``,
        plus ``{"s2", "pz2", "px2", "py2"}`` on a 26-slot V4 basis).
        Each spatial slot covers BOTH spin partners automatically.
    norb : int, default 18
        Basis width: 18 (legacy s,p,d) or 26 (V4, adding s'/p').

    Returns
    -------
    np.ndarray of shape ``(num_atoms, norb)``, float
        ``1.0`` at orbital positions ``(spatial*2, spatial*2+1)`` for
        every spatial label in ``active_orbitals[a]``, ``0.0`` elsewhere.
        This is the array that lives at
        ``gdata.node_features[a, 109:109+norb]``.
    """
    norb = int(norb)
    if norb not in SUPPORTED_BASIS_SIZES:
        raise ValueError(f"unsupported basis width {norb}; expected one of {SUPPORTED_BASIS_SIZES}")
    num_atoms = len(active_orbitals)
    mask = np.zeros((num_atoms, norb), dtype=np.float32)
    for a, spatial_list in enumerate(active_orbitals):
        for sp_label in spatial_list:
            if sp_label not in SPATIAL_LABEL_TO_INDEX:
                raise ValueError(
                    f"Unknown spatial orbital label {sp_label!r} for atom {a}. "
                    f"Valid labels: {sorted(SPATIAL_LABEL_TO_INDEX)}."
                )
            sp_idx = SPATIAL_LABEL_TO_INDEX[sp_label]
            if sp_idx * 2 + 1 >= norb:
                raise ValueError(
                    f"orbital {sp_label!r} on atom {a} needs slot "
                    f"{sp_idx * 2}-{sp_idx * 2 + 1}, beyond this graph's {norb}-slot "
                    f"basis. The primed shells (s2/p2) exist only in the V4 "
                    f"26-slot basis — check that the graph came from a V4 model."
                )
            mask[a, sp_idx * 2]     = 1.0
            mask[a, sp_idx * 2 + 1] = 1.0
    return mask


def _compact_orbital_map(
    active_orbitals: Sequence[Sequence[str]],
) -> Tuple[Dict[Tuple[int, int], int], int]:
    """Map ``(atom_idx, orbital_in_18) → compact_idx_in_user_hr``.

    Assumes the user's hr-model was built in row-major order over
    atoms; within each atom, the spatial orbitals appear in the
    order given by ``active_orbitals[a]``, and for each spatial
    orbital the up partner precedes the down partner.

    Returns
    -------
    mapping : dict
        ``{(atom_idx, orbital_in_18): compact_idx}``.
    total : int
        Total number of compact orbitals — must equal ``hr_model.size``.
    """
    mapping: Dict[Tuple[int, int], int] = {}
    cnt = 0
    for a, spatial_list in enumerate(active_orbitals):
        for sp_label in spatial_list:
            sp_idx = SPATIAL_LABEL_TO_INDEX[sp_label]
            for spin in (0, 1):
                mapping[(a, sp_idx * 2 + spin)] = cnt
                cnt += 1
    return mapping, cnt


# ---------------------------------------------------------------------
# Edge-target tensor from user's hr-model
# ---------------------------------------------------------------------
def build_edge_targets_from_hr(
    gdata,
    hr_model: tbmodels.Model,
    active_orbitals: Sequence[Sequence[str]],
    *,
    fermi_shift: float = 0.0,
    norb: Optional[int] = None,
) -> torch.Tensor:
    """Fill ``edge_targets[num_edges, norb, norb, 2]`` from the user's hr.

    For each PyG edge ``e = (atm1, atm2, R)`` and each orbital pair
    ``(orbital_in_18_i, orbital_in_18_j)`` that is active on its atom,
    looks up the corresponding matrix element in the user's hr-model
    and writes ``(Re, Im)`` into the target tensor. Inactive orbital
    pairs are left at zero.

    Handles the tbmodels (0,0,0)-doubling convention internally:
    ``H_physical(R=0) = 2 × hr_model.hop[(0,0,0)]`` because tbmodels'
    ``add_hop`` halves R=0 entries on input and ``hamilton(k)``
    re-doubles them on output. For R ≠ 0 the stored value is the
    physical hop.

    Args
    ----
    gdata : torch_geometric.data.Data
        PyG graph from the API embedding ``.pt``. Must carry
        ``edge_index``, ``edge_vectors``, ``inv_data``.
    hr_model : tbmodels.Model
        The user's Wannier Hamiltonian. ``hr_model.size`` must equal
        ``sum(2 * len(spatial_list) for spatial_list in active_orbitals)``.
    active_orbitals : sequence of (sequence of str)
        Per-atom spatial-orbital labels — see :func:`build_active_mask`.
    fermi_shift : float, default 0.0
        Constant subtracted from on-site diagonal entries before they
        become the target. Use this to align the user's hr-model
        Fermi reference with the Tailwater convention (E_F = 0). The
        shift is applied to *physical* on-site energies (after the 2×
        unfolding), so it works regardless of the user's input
        convention.

    Returns
    -------
    torch.Tensor of shape ``(num_edges, norb, norb, 2)``, float32
        ``[e, orbital_i, orbital_j, 0]`` and ``[..., 1]`` are the
        real and imaginary parts of the ``(orbital_i, orbital_j)``
        matrix element on edge ``e``.
    """
    # Basis width: taken from the graph the targets must line up with (18 legacy
    # / 26 V4), never assumed. A wrong width here writes the target block into
    # the wrong slots instead of failing, so it is resolved once, up front.
    if norb is None:
        norb = int(gdata.node_features.shape[1]) - NUM_ELEMENTS
    norb = int(norb)
    if norb not in SUPPORTED_BASIS_SIZES:
        raise ValueError(
            f"graph has {norb} orbital flags; expected one of {SUPPORTED_BASIS_SIZES}")

    # Resolve and sanity-check the orbital map.
    mapping, n_compact = _compact_orbital_map(active_orbitals)
    spin_lift = False
    if 2 * int(hr_model.size) == n_compact:
        # SPINLESS hr (no SOC): one Wannier function per spatial orbital.
        # Lift to the model's spinful basis as H_spinful = H_spinless x I_2
        # (spin-degenerate, zero spin-flip). kron(H, I2) lands each element at
        # compact index 2*spatial + spin — exactly _compact_orbital_map's
        # (spatial-outer, spin-inner) ordering.
        spin_lift = True
        print(f"[targets] spinless hr detected (size {hr_model.size} = "
              f"n_compact/2): applying spin-degenerate lift H x I2.")
    elif n_compact != int(hr_model.size):
        raise ValueError(
            f"Orbital-map size ({n_compact}) does not match hr_model.size "
            f"({hr_model.size}) or its spinless half. Check that "
            f"`active_orbitals` matches the projection scheme of the hr-file."
        )

    inv_data     = gdata.inv_data.detach().cpu().numpy()        # [num_edges, 3]
    edge_vectors = gdata.edge_vectors.detach().cpu().numpy()    # [num_edges, 3]
    num_edges    = int(inv_data.shape[0])

    # Per-atom active orbital_in_18 lists — precompute for inner loop speed.
    active_per_atom: List[List[int]] = []
    for spatial_list in active_orbitals:
        flat: List[int] = []
        for sp_label in spatial_list:
            sp_idx = SPATIAL_LABEL_TO_INDEX[sp_label]
            flat.append(sp_idx * 2)
            flat.append(sp_idx * 2 + 1)
        active_per_atom.append(flat)

    # Cache the R-blocks as dense complex arrays (one per stored R).
    hop_cache: Dict[Tuple[int, int, int], np.ndarray] = {}
    _I2 = np.eye(2, dtype=complex)
    for R, blk in hr_model.hop.items():
        R_tup = tuple(int(x) for x in R)
        arr   = np.asarray(blk.toarray() if hasattr(blk, "toarray") else blk,
                           dtype=complex)
        if spin_lift:
            arr = np.kron(arr, _I2)
        hop_cache[R_tup] = arr

    targets = np.zeros((num_edges, norb, norb, 2), dtype=np.float32)

    # NEW-format graphs index a per-graph R table and store bonds in a
    # geometric canonical direction, so the stored R can be EITHER sign of a
    # pair while tbmodels' hop dict keeps only one canonical half. On the new
    # format we therefore also look up the hermitian partner (-R, transposed
    # conjugate block). Legacy graphs (no R_table) keep the exact old lookup.
    _Rt = getattr(gdata, "R_table", None)
    _new_fmt = _Rt is not None
    R_lookup = _Rt.detach().cpu().numpy().astype(int) if _new_fmt else NeighBrs

    for e in range(num_edges):
        atm1, atm2, R_idx = int(inv_data[e, 0]), int(inv_data[e, 1]), int(inv_data[e, 2])
        R_vec = tuple(int(x) for x in R_lookup[R_idx])
        blk   = hop_cache.get(R_vec)
        conj_partner = False
        if blk is None and _new_fmt:
            blk = hop_cache.get(tuple(-x for x in R_vec))
            conj_partner = blk is not None
        if blk is None:
            continue                                # target stays zero
        is_self_loop = bool(np.linalg.norm(edge_vectors[e]) == 0)
        scale = 2.0 if R_vec == (0, 0, 0) else 1.0   # un-do tbmodels (0,0,0) halving

        for orbital_i in active_per_atom[atm1]:
            ci = mapping[(atm1, orbital_i)]
            for orbital_j in active_per_atom[atm2]:
                cj = mapping[(atm2, orbital_j)]
                val = scale * (np.conj(blk[cj, ci]) if conj_partner else blk[ci, cj])
                if is_self_loop and orbital_i == orbital_j:
                    val = val - fermi_shift
                targets[e, orbital_i, orbital_j, 0] = float(val.real)
                targets[e, orbital_i, orbital_j, 1] = float(val.imag)

    return torch.from_numpy(targets)


# ---------------------------------------------------------------------
# Per-material preparation
# ---------------------------------------------------------------------
def prepare_finetune_target(
    embed_path: str,
    hr_path_or_model: Union[str, tbmodels.Model],
    win_path: Optional[str] = None,
    *,
    active_orbitals: Optional[Sequence[Sequence[str]]] = None,
    fermi_shift: Optional[float] = None,
    out_path: Optional[str] = None,
    name: Optional[str] = None,
    stage1="auto",
) -> dict:
    """Build a per-material training/validation item.

    ``stage1`` : the built-in long-range shift becomes a fixed layer after the heads
    (tailwater.stage1_layer), so the heads are fitted with H = H_heads + U against your
    Wannier Hamiltonian -- the same H the API serves for the fine-tuned head. "auto" uses the
    latents stored in the embeddings file (fetch_embeddings_with_stage1) or an lr_heads.npz
    next to it; False trains the heads alone.

    Merges the API-supplied embedding (PyG ``Data`` with ``f_out`` /
    ``edge_feat`` from the backbone) with user-supplied targets
    derived from the user's Wannier hr-model.

    The canonical usage is to point at the same ``.win`` file you fed
    Wannier90 — the projection block (e.g. ``Bi: s, p, d`` /
    ``Se: s, p``) and the ``atoms_cart`` block together fully
    determine the per-atom orbital layout, and the helper
    :func:`active_orbitals_from_win` reconstructs the per-atom spatial
    list automatically. Customers therefore only need to provide
    ``(embed_path, hr_path, win_path)`` for each material:

    .. code-block:: python

        item = prepare_finetune_target(
            embed_path="outputs/Bi2Se3_embeddings.pt",
            hr_path_or_model="wannier_data/Bi2Se3_hr.dat",
            win_path="wannier_data/Bi2Se3.win",
        )

    Args
    ----
    embed_path : str
        Path to the embedding ``.pt`` from the API.
    hr_path_or_model : str | tbmodels.Model | SparseHR
        The target Wannier Hamiltonian, as any of: a sparse
        ``wannier90_hr.npz`` path (the Tailwater API's default output, a
        :class:`~tailwater.SparseHR`), a ``.hdf5`` path, a Wannier90
        ``_hr.dat`` path, an in-memory :class:`~tailwater.SparseHR`, or an
        already-loaded ``tbmodels.Model``. The format is chosen by
        extension; ``.npz`` is densified via ``SparseHR.to_tbmodels()``.
    win_path : str, optional
        Path to the matching ``.win`` file. When supplied,
        ``active_orbitals`` is derived from it automatically via
        :func:`active_orbitals_from_win`. Required unless you pass
        ``active_orbitals`` explicitly.
    active_orbitals : sequence of (sequence of str), optional
        Explicit per-atom spatial-orbital labels — see
        :func:`build_active_mask`. Overrides ``win_path`` if both are
        given. Useful when the user wants to fine-tune on a subspace
        smaller than the full Wannier projection.
    fermi_shift : float, optional
        Subtract this value (in eV) from every on-site diagonal entry
        so the resulting target has the Tailwater convention
        (E_F = 0). If left unset (``None``, the default), the value
        is read from the .win file's ``fermi_energy`` keyword
        automatically when ``win_path`` is supplied. Pass an explicit
        float to override (including ``0.0`` to disable shifting
        entirely).
    out_path : str, optional
        If given, the prepared item is also saved as a ``.pt`` file
        at this path for reuse in subsequent fine-tune runs.
    name : str, optional
        Free-form label for this material (echoed in training logs).
        Defaults to the embedding filename stem.

    Returns
    -------
    dict with the following keys:

      * ``"name"``       : str
      * ``"gdata"``      : PyG ``Data`` with ``edge_targets``
                            already attached and ``node_features``
                            updated with the (user- or .win-derived)
                            active mask.
      * ``"embed_path"`` : str (the input path, for traceability).
    """
    if not os.path.isfile(embed_path):
        raise FileNotFoundError(f"embed_path does not point to a file: {embed_path!r}")
    embed_pkg = torch.load(embed_path, map_location="cpu", weights_only=False)
    if not (isinstance(embed_pkg, dict) and "data" in embed_pkg):
        raise ValueError(
            f"embed_path must point to a dict-format .pt with a `data` key "
            f"(format produced by the API's "
            f"/upload_structure_and_download_embeddings/ endpoint). "
            f"Got top-level type {type(embed_pkg).__name__}."
        )
    gdata = embed_pkg["data"]
    from .stage1_layer import resolve_stage1
    resolve_stage1(gdata, stage1, embed_path, atoms=embed_pkg.get("atoms"), LM=embed_pkg.get("LM"),
                   payload=embed_pkg)

    # Resolve the hr-model
    from .sparse import SparseHR
    if isinstance(hr_path_or_model, SparseHR):
        # Sparse Tailwater Hamiltonian passed in memory — densify for
        # target extraction.
        hr_model = hr_path_or_model.to_tbmodels()
    elif isinstance(hr_path_or_model, str):
        path = hr_path_or_model
        if not os.path.isfile(path):
            raise FileNotFoundError(f"hr file does not exist: {path!r}")
        if path.lower().endswith(".npz"):
            # Sparse Tailwater output (wannier90_hr.npz, a SparseHR) —
            # densify to a tbmodels.Model for target extraction.
            hr_model = SparseHR.load(path).to_tbmodels()
        elif path.lower().endswith((".hdf5", ".h5")):
            hr_model = tbmodels.Model.from_hdf5_file(path)
        else:
            # Wannier90 *_hr.dat — tbmodels exposes this via
            # `from_wannier_files`. Pass the .win file alongside (when
            # available) so positions get assigned to nearest atoms;
            # otherwise tbmodels requires a `*_centres.xyz` that
            # customers rarely keep around.
            load_kwargs: Dict[str, object] = {"hr_file": path}
            if win_path is not None and os.path.isfile(win_path):
                load_kwargs["win_file"] = win_path
                load_kwargs["pos_kind"] = "nearest_atom"
            hr_model = tbmodels.Model.from_wannier_files(**load_kwargs)
    else:
        hr_model = hr_path_or_model

    # Resolve the per-atom active orbital layout.
    #   - Explicit `active_orbitals` always wins.
    #   - Otherwise, try the .win projection block first.
    #   - If that disagrees with the hr-file's actual orbital count
    #     (the typical "the user kept the API-style .win in the
    #     directory but Wannierized with a restricted projection"
    #     case), silently fall back to inferring from the hr-file's
    #     own position groupings.
    if active_orbitals is None:
        if win_path is not None:
            if not os.path.isfile(win_path):
                raise FileNotFoundError(f"win_path does not point to a file: {win_path!r}")
            try:
                win_orbitals = active_orbitals_from_win(win_path)
            except Exception as exc:
                print(f"[prepare_finetune_target] .win projection block could "
                      f"not be parsed ({type(exc).__name__}: {exc}); "
                      f"falling back to hr-file topology.")
                win_orbitals = None
            if win_orbitals is not None:
                expected = sum(2 * len(o) for o in win_orbitals)
                if expected == int(hr_model.size):
                    active_orbitals = win_orbitals
                elif expected == 2 * int(hr_model.size):
                    # SPINLESS hr with a matching .win projection: one Wannier
                    # function per spatial orbital (no SOC). Keep the .win
                    # orbitals — build_edge_targets_from_hr applies the
                    # spin-degenerate lift H x I2 downstream.
                    active_orbitals = win_orbitals
                else:
                    tag = (f" [{name}]" if name else "")
                    print(f"[prepare_finetune_target]{tag} .win projection "
                          f"implies {expected} compact orbitals but the hr-file "
                          f"has {int(hr_model.size)}. Falling back to per-atom "
                          f"shell inference from the hr-file's position "
                          f"groupings — typical when the directory's .win is "
                          f"the API-side full-projection file but the hr was "
                          f"Wannierized with a restricted projection.")
        if active_orbitals is None:
            # Either no .win path supplied, the parse failed, or the
            # .win disagreed with the hr — derive from hr topology.
            # First choice: the embedding graph's own orbital flags, when every atom's orbital count matches them
            # (any target computed by the API, extra shells included: Mo s+p+d+s', Cu s+p+d+s'+p'). Otherwise
            # infer shells from the per-atom counts, with the table that matches the graph's basis width.
            active_orbitals = active_orbitals_from_graph(gdata, hr_model)
            if active_orbitals is None:
                _norb_graph = int(gdata.node_features.shape[1]) - NUM_ELEMENTS
                active_orbitals = infer_active_orbitals_from_hr(
                    hr_model, norb=_norb_graph if _norb_graph in SUPPORTED_BASIS_SIZES else LEGACY_WANN)

    # Resolve fermi_shift: explicit user value > .win `fermi_energy` keyword > 0.
    if fermi_shift is None:
        if win_path is not None:
            ef_win = parse_win_fermi_energy(win_path)
            if ef_win is not None:
                fermi_shift = float(ef_win)
                tag = (f" [{name}]" if name else "")
                print(f"[prepare_finetune_target]{tag} using fermi_energy = "
                      f"{fermi_shift:+.6f} eV from {os.path.basename(win_path)} "
                      f"(subtracted from on-sites to set E_F = 0)")
            else:
                fermi_shift = 0.0
        else:
            fermi_shift = 0.0

    # Sanity: atom count must match between API graph and the resolved layout.
    num_atoms_api = int(gdata.node_features.shape[0])
    if len(active_orbitals) != num_atoms_api:
        src = (f"`active_orbitals` (explicit)" if win_path is None
               else f"`win_path`={win_path!r}")
        raise ValueError(
            f"{src} describes {len(active_orbitals)} atoms but the API "
            f"embedding describes {num_atoms_api} atoms. They must match — "
            f"the .win file used to build the user's hr must be the same "
            f"structure as the one uploaded to the API."
        )

    # Basis width of THIS graph: 18 for the legacy/INV families, 26 for V4.
    # node_features[:, 109:127] is a valid slice on a 26-wide graph too, so
    # hard-coding it would silently write the mask into the legacy slots and
    # leave the s'/p' flags at whatever the API set — wrong, with no error.
    norb = int(gdata.node_features.shape[1]) - NUM_ELEMENTS
    if norb not in SUPPORTED_BASIS_SIZES:
        raise ValueError(
            f"embedding graph has {norb} orbital flags; expected one of "
            f"{SUPPORTED_BASIS_SIZES}")

    # Build the (num_edges, norb, norb, 2) target tensor and unsqueeze the
    # leading K-axis the subspace losses expect.
    targets = build_edge_targets_from_hr(
        gdata, hr_model, active_orbitals, fermi_shift=fermi_shift, norb=norb,
    )
    gdata.edge_targets = targets.unsqueeze(1)        # (num_edges, 1, norb, norb, 2)

    # Stamp the user-supplied active mask into node_features[:, 109:109+norb].
    active_mask = build_active_mask(active_orbitals, norb=norb)
    nf = gdata.node_features.clone()
    nf[:, NUM_ELEMENTS:NUM_ELEMENTS + norb] = torch.from_numpy(active_mask).to(nf.dtype)
    gdata.node_features = nf

    if name is None:
        name = os.path.splitext(os.path.basename(embed_path))[0]

    item = {
        "name":       name,
        "gdata":      gdata,
        "embed_path": embed_path,
    }
    if out_path is not None:
        torch.save(item, out_path)
    return item


# ---------------------------------------------------------------------
# Directory-based bulk discovery
# ---------------------------------------------------------------------
def _first_glob_match(
    directory: str,
    patterns: Sequence[str],
) -> Optional[str]:
    """Return the first file in ``directory`` matching any of ``patterns``.

    Patterns are case-insensitive; a deterministic sort within each
    pattern ensures reproducible behavior across runs / filesystems.
    """
    import fnmatch
    try:
        names = sorted(os.listdir(directory))
    except (FileNotFoundError, NotADirectoryError):
        return None
    names_lower = [n.lower() for n in names]
    for pat in patterns:
        plow = pat.lower()
        for n, nl in zip(names, names_lower):
            if fnmatch.fnmatch(nl, plow):
                return os.path.join(directory, n)
    return None


def prepare_finetune_targets_from_directory(
    root_dir: str,
    *,
    embed_patterns: Sequence[str] = ("*embeddings*.pt", "*embedding*.pt"),
    # The user's own .win (typically named `wannier90.win`) is the
    # source of truth for the target's projection block. The API
    # writes its canonical .win as `input.win` next to the embedding,
    # so when both are present we want the user's. Glob patterns are
    # tried in order — exact name `wannier90.win` first, then any .win.
    win_patterns:   Sequence[str] = ("wannier90.win", "*.win"),
    hr_patterns:    Sequence[str] = ("*_hr.dat", "*_hr.hdf5", "*_hr.h5",
                                     "*_hr.npz", "*.npz"),
    out_dir:        Optional[str] = None,
    fermi_shift:    Optional[float] = None,
    strict:         bool  = False,
    sort_names:     bool  = True,
    generate_embedding: bool = False,
    user:           Optional[str] = None,
    password:       Optional[str] = None,
    embedding_filename: str = "embeddings.pt",
    force_regenerate: bool = False,
    api_url:        Optional[str] = None,
) -> List[dict]:
    """Auto-discover (embedding, hr, .win) triples from a tree of subdirectories.

    Layout convention::

        root_dir/
        ├── Bi2Se3/
        │   ├── embeddings.pt      <- from `/upload_structure_and_download_embeddings/`
        │   ├── wannier90.win      <- the user's
        │   └── wannier90_hr.npz   <- target H (sparse .npz, or `_hr.dat` / `_hr.hdf5`)
        ├── Bi2Te3/
        │   ├── embeddings.pt
        │   ├── wannier90.win
        │   └── wannier90_hr.dat
        ├── ...
        └── SnTe/
            └── ...

    One subdirectory per material; the **subdirectory name becomes the
    material name** for training logs and the cached ``.pt`` filename.
    Filenames inside each subdirectory can vary — the patterns below
    cover the common conventions.

    The function calls :func:`prepare_finetune_target` once per
    discovered subdirectory and returns the list of prepared items
    ready to hand to :func:`finetune_heads_multi`.

    Args
    ----
    root_dir : str
        Path to the directory containing one subdirectory per material.
    embed_patterns : sequence of str, default ``("*embeddings*.pt",
                     "*embedding*.pt")``
        Glob patterns (case-insensitive) used to locate the API
        embedding file within each subdirectory. First match wins.
    win_patterns : sequence of str, default ``("*.win",)``
        Glob patterns for the Wannier90 .win file.
    hr_patterns : sequence of str, default ``("*_hr.dat", "*_hr.hdf5",
                  "*_hr.h5", "*_hr.npz", "*.npz")``
        Glob patterns for the target hr-model file, tried in order.
        ``_hr.dat`` / HDF5 are read by ``tbmodels.Model``; the Tailwater
        sparse ``.npz`` (a :class:`~tailwater.SparseHR`) is densified via
        ``SparseHR.to_tbmodels()``. Explicit ``_hr.dat`` / HDF5 win over a
        ``.npz`` in the same directory (npz patterns are tried last).
    out_dir : str, optional
        If given, each prepared item is also saved as
        ``out_dir/{name}_target.pt`` for reuse on subsequent runs.
    fermi_shift : float, optional
        Forwarded to :func:`prepare_finetune_target` for every material.
        If left unset (``None``, the default), each material's
        ``fermi_energy`` keyword in its own .win file is used —
        every Hamiltonian gets shifted to its own ``E_F = 0`` zero,
        which is the convention training data follows in
        ``CleanedDataset.ipynb``. Pass a single float to apply the
        same shift to every material (overriding the per-.win
        lookup), or ``0.0`` to disable shifting entirely.
    strict : bool, default False
        If True, raise on the first subdirectory that's missing any of
        the three required files. If False (default), skip that
        subdirectory with a warning and continue.
    sort_names : bool, default True
        Process subdirectories in sorted-by-name order for reproducible
        training-set ordering.
    generate_embedding : bool, default False
        If True, the function makes one API call per subdirectory
        (using :func:`tw_api_call` with ``return_embeddings=True``) to
        generate any missing embedding ``.pt`` file. The Structure
        passed to the API is reconstructed from the subdirectory's
        own .win file via :func:`structure_from_win`, so the user only
        needs to drop the (``.win``, hr-file) pair into each
        subdirectory — the embedding is generated, saved as
        ``{subdir}/{embedding_filename}``, and then used as the target
        item like any other.
    user, password : str, optional
        HTTP Basic auth credentials for the API. Required when
        ``generate_embedding=True``; ignored otherwise.
    embedding_filename : str, default ``"embeddings.pt"``
        Filename used when saving a generated embedding inside each
        subdirectory.
    force_regenerate : bool, default False
        When ``generate_embedding=True``, controls whether to re-call
        the API for subdirectories that already have an embedding file
        (matched by ``embed_patterns``). Default ``False`` is
        idempotent: existing embeddings are reused, only missing ones
        are generated. Set to ``True`` to overwrite every embedding.
    api_url : str, optional
        Forwarded to :func:`tw_api_call` when ``generate_embedding=True``.
        Leave unset to hit the production endpoint
        (``https://api.tailwater.io``).

    Returns
    -------
    list of dict
        One entry per successfully-prepared material — same dict
        format as :func:`prepare_finetune_target` (with the material
        name set to the subdirectory name). Ready to pass straight to
        :func:`finetune_heads_multi` as ``train_targets`` /
        ``val_targets``.

    Example
    -------
    .. code-block:: python

        from tailwater import (
            prepare_finetune_targets_from_directory,
            finetune_heads_multi,
        )

        train_items = prepare_finetune_targets_from_directory(
            "datasets/train",
            out_dir="finetune_out/cache",
        )
        val_items   = prepare_finetune_targets_from_directory(
            "datasets/val",
            out_dir="finetune_out/cache",
        )

        finetune_heads_multi(
            train_targets = train_items,
            val_targets   = val_items,
            start_lr      = 5e-5, end_lr = 5e-7, num_epochs = 50,
            energy_range  = (-2.0, 2.0),
            decay_sigma   = 1.0,
            device        = "cuda",
            save_path     = "finetune_out",
        )
    """
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"root_dir does not exist or is not a directory: {root_dir!r}")
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)

    entries = sorted(os.listdir(root_dir)) if sort_names else os.listdir(root_dir)
    subdirs = [
        os.path.join(root_dir, name)
        for name in entries
        if os.path.isdir(os.path.join(root_dir, name))
    ]
    if not subdirs:
        raise ValueError(
            f"No subdirectories found in {root_dir!r}. Each material should "
            f"live in its own subdirectory containing the API embedding, the "
            f"user's .win, and the user's hr-file."
        )

    # ------------------------------------------------------------------
    # Optional: generate missing embeddings by calling the API
    # ------------------------------------------------------------------
    if generate_embedding:
        if not user or not password:
            raise ValueError(
                "generate_embedding=True requires `user` and `password` for "
                "API authentication. Either pass both or set generate_embedding=False."
            )
        # Lazy import — keeps the directory walker importable on hosts
        # without pymatgen/requests installed for users who just want to
        # use cached embeddings.
        from .client import tw_api_call

        print(f"[generate_embedding] scanning {len(subdirs)} subdirectories "
              f"for materials that need an embedding from the API ...")
        n_generated = 0
        n_skipped   = 0
        for sd in subdirs:
            name     = os.path.basename(sd)
            existing = _first_glob_match(sd, embed_patterns)
            win      = _first_glob_match(sd, win_patterns)
            if not force_regenerate and existing is not None:
                n_skipped += 1
                print(f"  [skip] {name}: embedding already present "
                      f"({os.path.basename(existing)}) — use force_regenerate=True to override")
                continue
            if win is None:
                msg = (f"{name}: cannot generate embedding without a .win file "
                       f"(in {sd!r})")
                if strict:
                    raise FileNotFoundError(msg)
                print(f"  [skip] {msg}")
                continue
            try:
                structure = structure_from_win(win)
            except Exception as exc:
                if strict:
                    raise
                print(f"  [skip] {name}: structure_from_win failed: "
                      f"{type(exc).__name__}: {exc}")
                continue
            # Embeddings with the built-in long-range shift stored inside the file , so the fine-tune trains
            # the heads with the long-range shift in the loop; nothing extra is written into the folder (its *.npz is the target).
            from .stage1_layer import fetch_embeddings_with_stage1
            print(f"  [api]  {name}: fetching embeddings (+ long-range latents) ...")
            try:
                response = fetch_embeddings_with_stage1(structure, user, password,
                                                        os.path.join(sd, embedding_filename), api_url=api_url)
            except Exception as exc:
                if strict:
                    raise
                print(f"  [fail] {name}: API call failed — {type(exc).__name__}: {exc}")
                continue
            saved_path = response.get("embeddings")
            print(f"  [done] {name}: saved embedding → "
                  f"{os.path.relpath(saved_path, sd) if saved_path else '?'}")
            n_generated += 1
        print(f"[generate_embedding] generated {n_generated} new embedding(s), "
              f"reused {n_skipped} existing.")

    items: List[dict] = []
    skipped: List[Tuple[str, str]] = []
    print(f"Scanning {root_dir!r} for (embedding, .win, hr) triples in "
          f"{len(subdirs)} subdirectories ...")
    for sd in subdirs:
        name = os.path.basename(sd)
        emb  = _first_glob_match(sd, embed_patterns)
        win  = _first_glob_match(sd, win_patterns)
        hrp  = _first_glob_match(sd, hr_patterns)

        missing = []
        if emb is None: missing.append("embedding")
        if win is None: missing.append(".win")
        if hrp is None: missing.append("hr-file")
        if missing:
            msg = (f"{name}: missing {', '.join(missing)} "
                   f"(in {sd!r})")
            if strict:
                raise FileNotFoundError(msg)
            print(f"  [skip] {msg}")
            skipped.append((name, ", ".join(missing)))
            continue

        out_path = (os.path.join(out_dir, f"{name}_target.pt")
                    if out_dir is not None else None)
        try:
            item = prepare_finetune_target(
                embed_path        = emb,
                hr_path_or_model  = hrp,
                win_path          = win,
                fermi_shift       = fermi_shift,
                out_path          = out_path,
                name              = name,
            )
        except Exception as exc:
            if strict:
                raise
            print(f"  [skip] {name}: {type(exc).__name__}: {exc}")
            skipped.append((name, f"{type(exc).__name__}: {exc}"))
            continue

        edges = int(item["gdata"].edge_targets.shape[0])
        # Count over the graph's own flag width, so a 26-slot V4 graph does not
        # report only its legacy orbitals.
        active = int(item["gdata"].node_features[:, NUM_ELEMENTS:].sum())
        print(f"  [ok]   {name}: {edges} edges, {active} active orbitals  "
              f"(embed={os.path.basename(emb)}, win={os.path.basename(win)}, "
              f"hr={os.path.basename(hrp)})")
        items.append(item)

    print(f"\nPrepared {len(items)} materials"
          f"{f' ({len(skipped)} skipped)' if skipped else ''}.")
    return items


# ---------------------------------------------------------------------
# VBM alignment (second pass, for semiconductors / insulators)
# ---------------------------------------------------------------------
def _band_edges_from_gdata(gdata, k_mesh: Tuple[int, int, int] = (4, 4, 4)) -> dict:
    """VBM / CBM / gap of the graph's TARGET Hamiltonian on a uniform k-mesh.

    Diagonalizes the FULL target H(k) built from ``gdata.edge_targets`` — the
    same construction :func:`Subspace_EigLoss` uses for its band reference —
    on an ``nx*ny*nz`` Monkhorst-Pack grid, then applies the same convention
    as :func:`wannier_wizard.compute_band_edges`: VBM = highest eigenvalue
    below 0, CBM = lowest above 0. This assumes the current zero of energy is
    ~E_F (true once the material is Fermi-aligned), so "below/above 0" means
    occupied/empty. Returns a dict with keys vbm / cbm / gap / is_metal /
    num_wann (vbm/cbm/gap may be None in degenerate one-sided spectra).
    """
    nx, ny, nz = (int(x) for x in k_mesh)
    kv = torch.tensor(
        [[i / nx, j / ny, k / nz]
         for i in range(nx) for j in range(ny) for k in range(nz)],
        dtype=torch.float32,
    )
    target      = gdata.edge_targets[:, 0, :, :, :]              # [E, 18, 18, 2]
    target_cplx = target[..., 0] + 1j * target[..., 1]
    full_map, num_wann = _build_full_orbital_mapping(gdata.node_features)
    if num_wann < 1:
        return {"vbm": None, "cbm": None, "gap": None,
                "is_metal": True, "num_wann": num_wann}
    NBt, _canon = resolve_R_table(gdata, NeighBrs, torch.device("cpu"))
    Hk  = construct_Hk_vectorized_subspace(
        target_cplx, gdata.inv_data, full_map, num_wann,
        kv, NBt, torch.device("cpu"), threshold=0.0,
        canonical_storage=_canon,
    )
    eigs = torch.linalg.eigvalsh(Hk).flatten().cpu().numpy()
    neg  = eigs[eigs < 0.0]
    pos  = eigs[eigs > 0.0]
    if neg.size == 0 and pos.size == 0:
        return {"vbm": 0.0, "cbm": 0.0, "gap": 0.0, "is_metal": True, "num_wann": num_wann}
    if neg.size == 0:
        return {"vbm": None, "cbm": float(pos.min()), "gap": None, "is_metal": True, "num_wann": num_wann}
    if pos.size == 0:
        return {"vbm": float(neg.max()), "cbm": None, "gap": None, "is_metal": True, "num_wann": num_wann}
    vbm, cbm = float(neg.max()), float(pos.min())
    gap = cbm - vbm
    return {"vbm": vbm, "cbm": cbm, "gap": gap,
            "is_metal": gap <= 0.0, "num_wann": num_wann}


def align_target_to_vbm(item: dict, k_mesh: Tuple[int, int, int] = (6, 6, 6),
                        min_gap: float = 0.1, if_metal: str = "skip",
                        verbose: bool = True) -> dict:
    """Second-pass VBM alignment: shift a Fermi-aligned target so VBM = 0.

    Run this AFTER a material has been Fermi-aligned (E_F = 0) — e.g. on an
    item returned by :func:`prepare_finetune_target` /
    :func:`prepare_finetune_targets_from_directory`. It computes the VBM of
    the graph's target Hamiltonian on a k-mesh and, for a gapped material
    (semiconductor / insulator), subtracts the VBM from the on-site diagonal
    so every eigenvalue shifts and the valence-band maximum lands at E = 0.

    Materials WITHOUT a real gap around E_F = 0 are left at E_F = 0, since
    "VBM" is ill-defined for them. "Gapped" means ``gap >= min_gap`` on the
    k-mesh. The ``min_gap`` guard matters because a metal/semimetal sampled
    on a finite grid usually shows a small *spurious* gap (the band-touching
    k-points fall between grid points) — for bulk Sb the apparent gap only
    shrinks from 0.24 eV (4^3) to 0.02 eV (12^3) without ever closing, so a
    plain ``gap <= 0`` test would never flag it. A threshold cleanly
    separates true insulators/semiconductors (gap well above `min_gap`) from
    that sampling artifact. Denser `k_mesh` also makes the VBM itself more
    accurate (catches an off-grid valence maximum).

    The shift touches only the on-site diagonal of the self-loop edges
    (active orbitals) — the same entries the Fermi shift acted on — so it
    composes exactly with pass 1: the net on-site offset is
    ``fermi_shift + vbm``.

    Mutates ``item["gdata"].edge_targets`` in place and attaches
    ``item["vbm_info"]``; returns the same ``item``.

    Parameters
    ----------
    item      : a prepared target dict (must carry ``gdata`` with
                ``edge_targets`` / ``node_features`` / ``edge_index`` /
                ``edge_vectors`` / ``inv_data``).
    k_mesh    : Monkhorst-Pack grid for the VBM search. Default (6, 6, 6).
    min_gap   : eV. Only align if the detected gap is at least this large;
                below it the material is treated as metallic and left at
                E_F = 0. Default 0.1. Lower it for genuine narrow-gap
                semiconductors (and use a denser `k_mesh`).
    if_metal  : {"skip", "warn", "raise"} — behaviour when the material is
                treated as metallic (gap < min_gap, or no gap at all).
                "skip"/"warn" keep it at E_F = 0 ("warn" also emits a
                ``RuntimeWarning``); "raise" errors.
    """
    if if_metal not in ("skip", "warn", "raise"):
        raise ValueError(f"if_metal must be 'skip'|'warn'|'raise', got {if_metal!r}")
    gdata = item["gdata"]
    name  = item.get("name", "?")
    edges = _band_edges_from_gdata(gdata, k_mesh=k_mesh)

    gapped = ((not edges["is_metal"]) and edges["vbm"] is not None
              and edges["gap"] is not None and edges["gap"] >= min_gap)
    if not gapped:
        reason = (f"gap {edges['gap']:.3f} eV < min_gap {min_gap} eV"
                  if edges["gap"] is not None else "no gap around E_F=0")
        msg = (f"align_target_to_vbm [{name}]: treated as metallic on the "
               f"{tuple(k_mesh)} k-mesh ({reason}; vbm={edges['vbm']}, "
               f"cbm={edges['cbm']}). Leaving the graph at E_F = 0.")
        if if_metal == "raise":
            raise RuntimeError(msg)
        if if_metal == "warn":
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        elif verbose:
            print(f"  [vbm] {name}: metallic / {reason} -> kept at E_F = 0.")
        item["vbm_info"] = {**edges, "vbm_shift": 0.0, "aligned": False}
        return item

    vbm = edges["vbm"]
    # Subtract VBM from the on-site diagonal (active orbitals of self-loop
    # edges) -> every eigenvalue shifts by -vbm, so the VBM (at `vbm` < 0)
    # moves to 0. Same entries the Fermi shift modified.
    et    = gdata.edge_targets                                  # [E, 1, norb, norb, 2]
    _norb = int(et.shape[2])                                    # 18 legacy / 26 V4
    is_sl = (gdata.edge_vectors.norm(dim=-1) == 0)
    sl    = is_sl.nonzero(as_tuple=True)[0]                     # self-loop edge idx
    atoms = gdata.edge_index[0][sl]                            # atom per self-loop
    active = (gdata.node_features[atoms, NUM_ELEMENTS:NUM_ELEMENTS + _norb] == 1
              ).to(et.dtype)                                    # [N_sl, norb]
    d = torch.arange(_norb)
    et[sl[:, None], 0, d[None, :], d[None, :], 0] -= vbm * active
    if verbose:
        print(f"  [vbm] {name}: gap={edges['gap']:.3f} eV, VBM was {vbm:+.4f} eV "
              f"-> shifted to 0.")
    item["vbm_info"] = {**edges, "vbm_shift": float(vbm), "aligned": True}
    return item


def prepare_finetune_targets_from_directory_vbm(
    root_dir: str, *,
    vbm_k_mesh: Tuple[int, int, int] = (6, 6, 6),
    vbm_min_gap: float = 0.1,
    vbm_if_metal: str = "warn",
    **kwargs,
) -> List[dict]:
    """Directory walker with a SECOND pass that puts each gapped material's
    VBM at E = 0.

    Pass 1 (Fermi alignment) is exactly
    :func:`prepare_finetune_targets_from_directory`: on-sites are shifted so
    E_F = 0 (from each ``.win``'s ``fermi_energy`` unless ``fermi_shift`` is
    passed). Pass 2 (VBM alignment) then, for every prepared graph, computes
    the VBM of the Fermi-aligned target and — for semiconductors / insulators
    — shifts it so VBM = 0 via :func:`align_target_to_vbm`. Metals are left at
    E_F = 0 (so the two conventions coexist by design: gapped systems land at
    VBM = 0, metals at E_F = 0).

    All keyword arguments of
    :func:`prepare_finetune_targets_from_directory` are accepted and
    forwarded (``out_dir``, ``fermi_shift``, ``strict``, ``generate_embedding``,
    ...). If ``out_dir`` is given, the VBM-aligned items are re-saved to the
    same ``{name}_target.pt`` cache files so the cache matches what is
    returned (pass 1 alone would leave the cache at E_F = 0).

    Extra parameters
    ----------------
    vbm_k_mesh   : Monkhorst-Pack grid for the VBM search. Default (6, 6, 6).
    vbm_min_gap  : eV. Minimum gap to treat a material as a
                   semiconductor/insulator worth VBM-aligning; below it it is
                   left at E_F = 0. Default 0.1 (rejects metals/semimetals
                   whose finite-mesh gap is a sampling artifact).
    vbm_if_metal : {"skip", "warn", "raise"} for materials treated as
                   metallic. Default "warn".

    Returns the same list of item dicts as the base walker, each with an
    added ``"vbm_info"`` key.
    """
    items = prepare_finetune_targets_from_directory(root_dir, **kwargs)
    out_dir = kwargs.get("out_dir")
    print(f"\n[vbm] second pass: aligning valence-band maximum to E=0 "
          f"(gap >= {vbm_min_gap} eV) across {len(items)} materials ...")
    n_aligned = 0
    for it in items:
        align_target_to_vbm(it, k_mesh=vbm_k_mesh, min_gap=vbm_min_gap,
                            if_metal=vbm_if_metal, verbose=True)
        n_aligned += int(it.get("vbm_info", {}).get("aligned", False))
        if out_dir is not None:                       # keep the .pt cache consistent
            torch.save(it, os.path.join(out_dir, f"{it['name']}_target.pt"))
    print(f"[vbm] VBM-aligned {n_aligned}/{len(items)} materials "
          f"({len(items) - n_aligned} left at E_F=0 — metallic / gapless).")
    return items


# ---------------------------------------------------------------------
# Multi-material fine-tuning
# ---------------------------------------------------------------------
def _load_item(item: Union[str, dict]) -> dict:
    """Resolve a target either as a dict (already prepared) or a .pt path."""
    if isinstance(item, dict):
        return item
    if isinstance(item, str):
        return torch.load(item, map_location="cpu", weights_only=False)
    raise TypeError(
        f"Targets must be dicts (from prepare_finetune_target) or paths to "
        f".pt files written by prepare_finetune_target — got {type(item).__name__}."
    )


def _losses(
    gdata,
    edge_pred_r: torch.Tensor,
    onsite_pred_r: torch.Tensor,
    e_lo: float,
    e_hi: float,
    decay_sigma: float,
    KVECS: torch.Tensor,
    h_mse_weight: float,
    eig_weight: float,
    loss_mode: str,
) -> Tuple[torch.Tensor, float]:
    """Compute total loss + eigenvalue scalar for one material."""
    if loss_mode == "subspace":
        hmse = Subspace_H_MSE_Loss(gdata, edge_pred_r, onsite_pred_r, e_lo, e_hi)
        eig  = Subspace_EigLoss(
            gdata, edge_pred_r, onsite_pred_r,
            KVECS, NeighBrs, e_lo, e_hi, decay_sigma=decay_sigma,
        )
        return (h_mse_weight * hmse + eig_weight * eig), float(eig.item())
    elif loss_mode == "eig_only":
        if not hasattr(gdata, "target_eigs"):
            # A Wannier (H(R)) target has no stored DFT eigenvalues: "eigenvalues only" is then the subspace
            # eigenvalue loss against the target H's own bands, without the H-MAE term.
            eig = Subspace_EigLoss(
                gdata, edge_pred_r, onsite_pred_r,
                KVECS, NeighBrs, e_lo, e_hi, decay_sigma=decay_sigma,
            )
            return eig_weight * eig, float(eig.item())
        eig = Eigenvalue_Only_Loss(
            gdata, edge_pred_r, onsite_pred_r, e_lo, e_hi, decay_sigma=decay_sigma,
        )
        return eig, float(eig.item())
    raise ValueError(f"loss_mode must be 'subspace' or 'eig_only', got {loss_mode!r}")


def finetune_heads_multi(
    train_targets: Sequence[Union[str, dict]],
    *,
    start_lr: float,
    end_lr: float,
    num_epochs: int,
    energy_range: Tuple[float, float],
    decay_sigma: float,
    device,
    save_path: str,
    val_targets: Optional[Sequence[Union[str, dict]]] = None,
    val_every: int = 5,
    loss_mode: str = "subspace",
    heads_checkpoint: Optional[str] = None,
    h_mse_weight: float = 1.0,
    eig_weight: float = 1.0,
    kgrid_n: int = 4,
    grad_clip: float = 1.0,
) -> str:
    """Fine-tune the heads on a set of (API-embedding, user-hr) pairs.

    Args
    ----
    train_targets : sequence of dict or str
        Each entry is either a dict from :func:`prepare_finetune_target`
        or a path to a ``.pt`` file written by that function.
    start_lr, end_lr, num_epochs
        Cosine-annealed AdamW. One *epoch* visits every material in
        ``train_targets`` once, accumulating gradients across them,
        then takes a single optimizer step (full-batch GD over
        materials).
    energy_range : (float, float)
        Subspace energy window ``(e_lo, e_hi)``, eV. Eigenvalues outside
        this window are excluded from the loss for *every* material.
    decay_sigma : float
        Gaussian sigma for eigenvalue weighting around the window center.
    device : str | torch.device
        Where to run the forward / backward. Each material's PyG ``Data``
        is moved here per-step and freed immediately after; only the
        heads model lives on ``device`` for the duration of training.
    save_path : str
        Output directory (created if missing). Final checkpoint lands at
        ``save_path/HeadsFT_multi_final.pth``.
    val_targets : sequence of dict or str, optional
        Held-out validation materials. If supplied, the mean validation
        eigenvalue loss is reported every ``val_every`` epochs and the
        best-val checkpoint is kept at
        ``save_path/HeadsFT_multi_best.pth``.
    val_every : int, default 5
        Validation cadence in epochs.
    loss_mode : {"subspace", "eig_only"}, default "subspace"
        Which loss formula to use (mirrors :func:`subspace_projection`).
    heads_checkpoint : str, optional
        Starting HeadsOnly checkpoint. Defaults to the packaged
        ``HeadsOnly_MACE.pth`` bundled with tailwater.
    h_mse_weight, eig_weight : float, default 1.0 / 1.0
        Per-term weights for the ``"subspace"`` loss combination
        ``h_mse_weight * H_MAE + eig_weight * eig``. Both default to 1.0
        (equal weighting of the matrix-element MAE and the eigenvalue
        loss); adjust either to re-balance — e.g. lower ``h_mse_weight``
        to lean on the band (eigenvalue) fit, or raise it to pin the
        individual matrix elements more tightly.
    kgrid_n : int, default 4
        Size of the k-mesh used in the eigenvalue loss (n × n × n
        Monkhorst-Pack sampling, same convention as
        :func:`subspace_projection`).
    grad_clip : float, default 1.0
        Max ℓ₂ norm for ``torch.nn.utils.clip_grad_norm_``. Set to
        ``0.0`` or a very large value to disable.

    Returns
    -------
    str
        Path to the final HeadsFT checkpoint (loadable into
        :class:`tailwater.HeadsOnly` for downstream inference).
    """
    if loss_mode not in ("subspace", "eig_only"):
        raise ValueError(f"loss_mode must be 'subspace' or 'eig_only', got {loss_mode!r}")
    if len(train_targets) == 0:
        raise ValueError("train_targets is empty — provide at least one material.")

    e_lo, e_hi = float(energy_range[0]), float(energy_range[1])

    os.makedirs(save_path, exist_ok=True)
    device = torch.device(device) if isinstance(device, str) else device

    # ---- Load all train + val items into CPU memory once ----
    train_items = [_load_item(t) for t in train_targets]
    val_items   = [_load_item(t) for t in (val_targets or [])]

    print(f"[multi-finetune] train = {len(train_items)} materials, "
          f"val = {len(val_items)} materials, "
          f"loss_mode = {loss_mode!r}, "
          f"window = [{e_lo:+.3f}, {e_hi:+.3f}] eV")

    # ---- Heads model ----
    if heads_checkpoint is None:
        heads_checkpoint = default_heads_checkpoint_for(train_items[0]["gdata"])
        print(f"[model] using packaged HeadsOnly checkpoint: {heads_checkpoint}")
    model = load_heads_only_checkpoint(heads_checkpoint, map_location=device).to(device)
    _data_fam = data_family_of(train_items[0]["gdata"])
    if getattr(model, "backbone_family", "legacy") != _data_fam:
        print(f"[model] WARNING: init head family "
              f"({getattr(model, 'backbone_family', 'legacy')}) != embeddings "
              f"family ({_data_fam}); saved heads will be stamped {_data_fam}.")
    model.backbone_family = _data_fam
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[model] HeadsOnly loaded — {n_total:,} trainable params, "
          f"irreps_in = {model.irreps_in}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=start_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, num_epochs), eta_min=end_lr,
    )

    KVECS = _build_kgrid(kgrid_n)

    train_hist: List[Tuple[int, float, float]]   = []     # (epoch, total_loss, eig)
    val_hist:   List[Tuple[int, float]]          = []     # (epoch, mean_eig)
    best_val   = float("inf")
    best_path  = os.path.join(save_path, "HeadsFT_multi_best.pth")
    final_path = os.path.join(save_path, "HeadsFT_multi_final.pth")

    start_time = time.perf_counter()
    for epoch in range(num_epochs):
        # -------------------------- train ---------------------------
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_eig  = 0.0
        valid_n    = 0

        for item in train_items:
            gdata = item["gdata"].to(device)
            try:
                edge_pred, onsite_pred = model(gdata)
                _W = int(gdata.node_features.shape[1]) - NUM_ELEMENTS   # 18 legacy / 26 V4
                edge_pred_r   = edge_pred.reshape  (gdata.edge_index.shape[1], _W, _W, 2)
                onsite_pred_r = onsite_pred.reshape(gdata.node_features.shape[0], _W, _W, 2)
                loss, eig_val = _losses(
                    gdata, edge_pred_r, onsite_pred_r,
                    e_lo, e_hi, decay_sigma, KVECS,
                    h_mse_weight, eig_weight, loss_mode,
                )
                if not torch.isfinite(loss):
                    print(f"  [warn] non-finite loss on {item['name']!r} "
                          f"@ epoch {epoch+1}; skipping this material")
                    continue
                loss.backward()
                total_loss += float(loss.item())
                total_eig  += eig_val
                valid_n    += 1
            except torch.cuda.OutOfMemoryError:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"  [warn] CUDA OOM on {item['name']!r} @ epoch {epoch+1}; "
                      f"skipping this material")

        if valid_n == 0:
            print(f"Epoch {epoch+1:>3d}/{num_epochs}  ALL non-finite — no step")
            scheduler.step()
            continue

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        scheduler.step()

        mean_loss = total_loss / valid_n
        mean_eig  = total_eig  / valid_n
        train_hist.append((epoch + 1, mean_loss, mean_eig))
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch+1:>3d}/{num_epochs}  LR {lr_now:.3e}  "
              f"mean loss {mean_loss:.6e}  mean eig {mean_eig:.6e}  "
              f"({valid_n}/{len(train_items)} materials)")

        # ----------------------- validation -------------------------
        if val_items and ((epoch + 1) % val_every == 0 or epoch + 1 == num_epochs):
            model.eval()
            v_eig = 0.0
            v_n   = 0
            with torch.no_grad():
                for v in val_items:
                    g = v["gdata"].to(device)
                    edge_pred, onsite_pred = model(g)
                    _W = int(g.node_features.shape[1]) - NUM_ELEMENTS   # 18 legacy / 26 V4
                    edge_pred_r   = edge_pred.reshape  (g.edge_index.shape[1], _W, _W, 2)
                    onsite_pred_r = onsite_pred.reshape(g.node_features.shape[0], _W, _W, 2)
                    _, eig_val = _losses(
                        g, edge_pred_r, onsite_pred_r,
                        e_lo, e_hi, decay_sigma, KVECS,
                        h_mse_weight, eig_weight, loss_mode,
                    )
                    v_eig += eig_val
                    v_n   += 1
            mean_v = v_eig / max(1, v_n)
            val_hist.append((epoch + 1, mean_v))
            tag = ""
            if mean_v < best_val:
                best_val = mean_v
                torch.save(
                    {
                        "heads_state_dict":  model.state_dict(),
                        "irreps_in":         str(model.irreps_in),
                        "backbone_family":   getattr(model, "backbone_family", "legacy"),
                        "head_config":       (model.head_config() if hasattr(model, "head_config") else None),
                        "energy_range":      (e_lo, e_hi),
                        "epoch":             epoch + 1,
                        "val_eig":           best_val,
                    },
                    best_path,
                )
                tag = "  *NEW BEST*"
            print(f"       [val]   mean eig {mean_v:.6e}{tag}")

    elapsed = time.perf_counter() - start_time
    print(f"\n[train] {num_epochs} epochs in {elapsed:.1f} s "
          f"({elapsed / max(1, num_epochs):.2f} s / epoch)")

    # ---- Save the final checkpoint ----
    torch.save(
        {
            "heads_state_dict":  model.state_dict(),
            "irreps_in":         str(model.irreps_in),
            "backbone_family":   getattr(model, "backbone_family", "legacy"),
                        "head_config":       (model.head_config() if hasattr(model, "head_config") else None),
            "loss_mode":         loss_mode,
            "energy_range":      (e_lo, e_hi),
            "decay_sigma":       decay_sigma,
            "start_lr":          start_lr,
            "end_lr":            end_lr,
            "num_epochs":        num_epochs,
            "train_history":     train_hist,
            "val_history":       val_hist,
            "n_train_materials": len(train_items),
            "n_val_materials":   len(val_items),
            "best_val_eig":      best_val if val_items else None,
        },
        final_path,
    )
    print(f"[save] final HeadsFT_multi -> {final_path}")
    if val_items:
        print(f"[save] best-val HeadsFT_multi -> {best_path}  (val_eig = {best_val:.6e})")
    return final_path
