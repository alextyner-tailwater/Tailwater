"""Structures: reading, canonical form for upload, geometry classification, k-paths and surface frames.

Every function accepts a pymatgen ``Structure``, an ASE ``Atoms`` or a file path.
"""
from __future__ import annotations

import re
from itertools import product
from typing import List, Optional, Sequence

import numpy as np

__all__ = ["read", "to_pymatgen", "to_ase", "canonical", "vacuum_axes", "classify", "assess_long_range",
           "kpath", "kpath_points", "default_kmesh", "surface_frame", "surface_kpath",
           "conventional_to_input_miller", "pretty_label"]


# ------------------------------------------------------------------ I/O and conversions
def read(path):
    """File -> ASE Atoms. pymatgen first (CIF symmetry handling), ASE for everything else."""
    return to_ase(_read_pmg_or_ase(path))


def _read_pmg_or_ase(path):
    from pymatgen.core import Structure
    try:
        return Structure.from_file(str(path))
    except Exception:
        from ase.io import read as ase_read
        at = ase_read(str(path))
        if not np.all(at.pbc) or abs(at.cell.volume) < 1e-6:
            raise ValueError("Tailwater needs a periodic structure with a full 3D cell (pad molecules or slabs "
                             "with vacuum).")
        return at


def to_pymatgen(x):
    """pymatgen Structure from a Structure, Atoms or path."""
    from pymatgen.core import Structure
    if isinstance(x, Structure):
        return x
    if isinstance(x, (str,)) or hasattr(x, "__fspath__"):
        x = _read_pmg_or_ase(x)
        if isinstance(x, Structure):
            return x
    from pymatgen.io.ase import AseAtomsAdaptor
    return AseAtomsAdaptor.get_structure(x)


def to_ase(x):
    """ASE Atoms from a Structure, Atoms or path."""
    from ase import Atoms
    if isinstance(x, Atoms):
        return x
    if isinstance(x, (str,)) or hasattr(x, "__fspath__"):
        x = _read_pmg_or_ase(x)
        if isinstance(x, Atoms):
            return x
    from pymatgen.io.ase import AseAtomsAdaptor
    return AseAtomsAdaptor.get_atoms(x)


def canonical(x, tol: float = 1e-8):
    """pymatgen Structure with every fractional coordinate in [0, 1).

    Coordinates within ``tol`` below a cell face (e.g. -1e-17 for an atom at the origin, or 0.99999999999) are
    snapped onto the face at 0, so an atom never ends up on the far side of the cell because of round-off. The
    atom ORDER is preserved (the Hamiltonian's orbital order follows it)."""
    from pymatgen.core import Structure
    s = to_pymatgen(x)
    f = np.asarray(s.frac_coords, float)
    f = f - np.floor(f + tol)
    f[np.abs(f) < tol] = 0.0
    f[f >= 1.0 - tol] = 0.0
    return Structure(s.lattice, s.species, f, coords_are_cartesian=False,
                     site_properties=s.site_properties or None)


# ------------------------------------------------------------------ geometry
def vacuum_axes(x, min_gap: float = 5.0) -> List[int]:
    """Cell axes (0, 1, 2) across which the structure has a vacuum gap of at least ``min_gap`` Angstrom."""
    from .long_range import classify_geometry
    return [int(a) for a in classify_geometry(to_ase(x), vacuum_min=min_gap)["vacuum_axes"]]


def classify(x, min_gap: float = 5.0) -> dict:
    """Geometry kind (bulk / slab / wire / particle) and vacuum axes (``tailwater.long_range.classify_geometry``)."""
    from .long_range import classify_geometry
    g = classify_geometry(to_ase(x), vacuum_min=min_gap)
    return dict(kind=g["kind"], vacuum_axes=[int(a) for a in g["vacuum_axes"]],
                **{k: v for k, v in g.items() if k not in ("kind", "vacuum_axes")})


def assess_long_range(x) -> dict:
    """From the structure alone: is long-range post-processing advisable? (the desktop app's Structure panel)

    Returns ``level`` ("recommended" | "suggested" | "not_needed" | "unknown"), a headline, reasons, the geometry
    kind, detected material domains, whether the stack is planar and along which axis, and the vacuum axes. The
    polar-field decision itself needs the Hamiltonian's charges, so a planar geometry is "worth checking", not
    certain."""
    from .lineup import ZeroFieldLineup
    from .long_range import _planar_axis, classify_geometry
    atoms = to_ase(x)
    geom = classify_geometry(atoms)
    try:
        lu = ZeroFieldLineup(None, atoms, verbose=False)
        lu._detect_domains()
        domains = {d.label: d.formula for d in lu.domains}
        groups = {d.label: d.atoms for d in lu.domains}
        axis, _ = _planar_axis(atoms, groups, geom, 5.0, "auto")
    except Exception as e:                                    # detection is advisory only
        return dict(level="unknown", geometry=geom["kind"], domains={}, planar=False,
                    headline="Could not analyse the structure for long-range effects.",
                    reasons=[f"{type(e).__name__}: {e}"], vacuum_axes=[int(a) for a in geom["vacuum_axes"]])
    kind = geom["kind"]
    planar = axis is not None
    if planar and kind == "bulk" and len(domains) >= 2:
        kind = "superlattice"
    reasons = []
    if len(domains) >= 2:
        level = "recommended"
        reasons.append(f"{len(domains)} materials detected ({', '.join(domains.values())}): the raw model "
                       "compresses band offsets between them, so band alignment is needed.")
        if planar:
            reasons.append(f"The materials are stacked along a{axis + 1}: polar interface fields will also be "
                           "checked.")
    elif kind == "slab" and planar:
        level = "suggested"
        reasons.append(f"Slab with vacuum along a{axis + 1}: a polar surface can carry a macroscopic field the "
                       "local model cannot see; long_range checks the bound charge and applies a field only if "
                       "it is significant.")
    else:
        level = "not_needed"
        what = {"bulk": "a single-material bulk crystal", "wire": "a single-material wire",
                "particle": "a single-material particle", "slab": "a single-material slab"}.get(kind, kind)
        reasons.append(f"This is {what}. The Hamiltonian is already referenced to its Fermi level, and there is "
                       "no interface or planar polar field to correct.")
    headline = {"recommended": "Long-range correction recommended", "suggested": "Long-range check suggested",
                "not_needed": "No long-range correction needed"}[level]
    return dict(level=level, headline=headline, reasons=reasons, geometry=kind, domains=domains, planar=planar,
                axis=None if axis is None else int(axis), vacuum_axes=[int(a) for a in geom["vacuum_axes"]])


def default_kmesh(x, density: float = 30.0, vacuum_axes_: Sequence[int] = (), cap: int = 24) -> List[int]:
    """Monkhorst-Pack-like mesh with ``n_i ~ density * |b_i| / 2pi`` (>= 2, so the tetrahedron method applies),
    1 along vacuum axes, capped at ``cap``."""
    atoms = to_ase(x)
    rec = np.linalg.norm(np.asarray(atoms.cell.reciprocal()), axis=1)
    nk = [max(2, int(np.ceil(density * r))) for r in rec]
    for a in vacuum_axes_:
        nk[int(a)] = 1
    return [int(min(n, cap)) for n in nk]


# ------------------------------------------------------------------ k-paths
_GREEK = {"GAMMA": "Γ", "Gamma": "Γ", "SIGMA": "Σ", "Sigma": "Σ", "DELTA": "Δ", "Delta": "Δ",
          "LAMBDA": "Λ", "Lambda": "Λ"}


def pretty_label(label: str) -> str:
    """seekpath / LaTeX k-point label -> plain unicode (GAMMA -> Γ, X_1 -> X₁)."""
    s = str(label).replace("$", "").replace("\\", "")
    s = re.sub(r"(?:mathrm|textrm|rm)\{([^}]*)\}", r"\1", s)
    for k, v in _GREEK.items():
        s = s.replace(k, v)
    return re.sub(r"_\{?(\w)\}?", lambda m: "₀₁₂₃₄₅₆₇₈₉"[int(m.group(1))] if m.group(1).isdigit()
                  else m.group(1), s)


def kpath(x, vacuum_axes_: Optional[Sequence[int]] = None, symprec: float = 1e-3) -> List[dict]:
    """High-symmetry path for the structure, in the INPUT cell's fractional reciprocal coordinates.

    Returns ``[{label, k, jump}]`` nodes; ``jump=True`` marks a discontinuity before that node. For slabs and wires
    only segments that stay in the periodic plane are kept (no dispersion across vacuum). Needs ``seekpath``."""
    from .wannier_wizard import _seekpath_auto_path
    st = to_pymatgen(x)
    kp, labels, breaks = _seekpath_auto_path(st, symprec=symprec)
    kp = [np.asarray(k, float) for k in kp]
    breaks = set(int(b) for b in breaks)
    vac = list(vacuum_axes(st)) if vacuum_axes_ is None else list(vacuum_axes_)
    if vac:
        keep = [i for i in range(len(kp) - 1) if (i + 1) not in breaks
                and all(abs(kp[i][a]) < 1e-8 and abs(kp[i + 1][a]) < 1e-8 for a in vac)]
        nodes, new_breaks = [], set()
        for i in keep:
            if nodes and np.allclose(nodes[-1][0], kp[i]):
                nodes.append((kp[i + 1], labels[i + 1]))
            else:
                if nodes:
                    new_breaks.add(len(nodes))
                nodes += [(kp[i], labels[i]), (kp[i + 1], labels[i + 1])]
        if len(nodes) >= 2:
            kp, labels, breaks = [n[0] for n in nodes], [n[1] for n in nodes], new_breaks
        else:
            kp, labels, breaks = _generic_2d_path(vac)
    return [dict(label=pretty_label(lbl), k=[round(float(v), 6) for v in k], jump=(i in breaks))
            for i, (k, lbl) in enumerate(zip(kp, labels))]


def _generic_2d_path(vac):
    per = [a for a in range(3) if a not in vac]
    pts = [np.zeros(3)]
    for a in per:
        p = np.zeros(3)
        p[a] = 0.5
        pts.append(p)
    if len(per) == 2:
        p = np.zeros(3)
        p[per] = 0.5
        pts.insert(2, p)
    pts.append(np.zeros(3))
    names = ["Γ", "X", "M", "Y", "Γ"][:len(pts) - 1] + ["Γ"]
    return pts, names, set()


def kpath_points(nodes, cell, density: float = 40.0, min_per_segment: int = 4):
    """Sample a node list (from :func:`kpath`, or ``[{label, k, jump}]`` / ``[(label, k)]`` you write) into
    fractional k-points with ~``density`` points per 1/Angstrom of path.

    Returns ``(kpts (N, 3), x (N,) path coordinate in 1/A, ticks [(x, label)], breaks [x positions])``."""
    from .conventions import recip
    B = recip(cell)
    nodes = [n if isinstance(n, dict) else dict(label=n[0], k=n[1], jump=False) for n in nodes]
    kpts, xs, ticks, breaks = [], [], [], []
    x = 0.0
    for i in range(len(nodes) - 1):
        a, b = np.asarray(nodes[i]["k"], float), np.asarray(nodes[i + 1]["k"], float)
        if nodes[i + 1].get("jump"):
            breaks.append(x)
            ticks.append((x, f"{nodes[i]['label']}|{nodes[i + 1]['label']}"))
            continue
        L = float(np.linalg.norm((b - a) @ B))
        n = max(min_per_segment, int(np.ceil(L * density)))
        t = np.linspace(0, 1, n, endpoint=False)
        if not ticks or abs(ticks[-1][0] - x) > 1e-12:
            ticks.append((x, nodes[i]["label"]))
        kpts.append(a[None] + t[:, None] * (b - a)[None])
        xs.append(x + t * L)
        x += L
    last = np.asarray(nodes[-1]["k"], float)
    kpts.append(last[None])
    xs.append(np.array([x]))
    ticks.append((x, nodes[-1]["label"]))
    return np.concatenate(kpts), np.concatenate(xs), ticks, breaks


# ------------------------------------------------------------------ surfaces
def conventional_to_input_miller(miller, x, max_index: int = 6) -> List[int]:
    """(hkl) of the conventional standard cell -> the same plane in the input cell's Miller indices.

    spglib re-orients Cartesian axes when it standardises, so the plane normal is rotated back with
    ``std_rotation_matrix`` before matching."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    structure = to_pymatgen(x)
    sga = SpacegroupAnalyzer(structure, symprec=1e-3)
    conv = sga.get_conventional_standard_structure()
    ds = sga.get_symmetry_dataset()
    R = np.array(ds["std_rotation_matrix"] if isinstance(ds, dict) else ds.std_rotation_matrix)
    n = np.asarray(miller, float) @ np.linalg.inv(np.asarray(conv.lattice.matrix)).T
    n = R.T @ n
    n /= np.linalg.norm(n)
    Binv = np.linalg.inv(np.asarray(structure.lattice.matrix)).T
    best = None
    for c in product(range(-max_index, max_index + 1), repeat=3):
        if not any(c) or np.gcd.reduce(np.abs(c)) != 1:
            continue
        v = np.asarray(c, float) @ Binv
        res = 1 - abs(np.dot(v, n)) / np.linalg.norm(v)
        key = (round(res, 9), sum(abs(t) for t in c), [-t for t in c])
        if best is None or key < best[0]:
            best = (key, list(c), np.sign(np.dot(v, n)))
    return [int(t * best[2]) for t in best[1]]


def surface_frame(x, miller, setting: str = "conventional") -> dict:
    """Surface cell for (hkl): the integer matrix M (rows = new vectors in units of the input cell, third row out
    of plane), in-plane lengths and angle, cells per layer, 2D lattice kind and its automatic surface-BZ path.

    ``setting="conventional"`` reads (hkl) in the conventional standard cell (what papers quote) and converts to
    the input cell; ``"input"`` uses the input cell's indices directly."""
    from .surface_charge import miller_supercell_matrix
    st = to_pymatgen(x)
    A = np.asarray(st.lattice.matrix)
    m = [int(v) for v in miller]
    if not any(m):
        raise ValueError("Miller indices cannot all be zero.")
    if setting == "conventional":
        m = conventional_to_input_miller(m, st)
    elif setting not in ("input", "primitive"):
        raise ValueError("setting must be 'conventional' or 'input'")
    M = np.asarray(miller_supercell_matrix(m, A), int)
    B = M @ A
    ang = float(np.degrees(np.arccos(np.dot(B[0], B[1]) / np.linalg.norm(B[0]) / np.linalg.norm(B[1]))))
    kp, labels, kind = surface_kpath(M, A)
    return dict(miller_input=m, matrix=M.tolist(), a=float(np.linalg.norm(B[0])), b=float(np.linalg.norm(B[1])),
                gamma=ang, cells_per_layer=int(round(abs(np.linalg.det(M)))), lattice=kind,
                path=[dict(label=lbl, k=[float(k[0]), float(k[1]), 0.0]) for lbl, k in zip(labels, kp)])


def surface_kpath(M, cell):
    """Automatic surface-BZ path in the reoriented cell's fractional coordinates (k3 = 0) from the 2D lattice:
    square Γ-X-M-Γ, rectangular Γ-X-S-Y-Γ, hexagonal Γ-M-K-Γ, otherwise Γ-X-S-Y-Γ through the shorter zone corner.
    Returns ``(nodes, labels, kind)``."""
    B = np.asarray(M, float) @ np.asarray(cell, float)
    a, b = np.linalg.norm(B[0]), np.linalg.norm(B[1])
    cosg = np.dot(B[0], B[1]) / a / b
    rec = np.linalg.inv(B).T[:2]
    same = abs(a - b) < 1e-3 * max(a, b)
    if same and abs(abs(cosg) - 0.5) < 1e-3:
        cands = [np.array(c) for c in ([1 / 3, 1 / 3, 0], [1 / 3, -1 / 3, 0], [2 / 3, 1 / 3, 0], [1 / 3, 2 / 3, 0])]
        target = np.linalg.norm(rec[0]) / np.sqrt(3)
        K = min(cands, key=lambda c: abs(np.linalg.norm(c[:2] @ rec) - target))
        return [[0, 0, 0], [0.5, 0, 0], K.tolist(), [0, 0, 0]], ["Γ", "M", "K", "Γ"], "hexagonal"
    if abs(cosg) < 1e-3:
        if same:
            return [[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0, 0, 0]], ["Γ", "X", "M", "Γ"], "square"
        return ([[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0], [0, 0, 0]], ["Γ", "X", "S", "Y", "Γ"],
                "rectangular")
    corner = min(([0.5, 0.5, 0], [0.5, -0.5, 0]), key=lambda c: np.linalg.norm(np.asarray(c[:2]) @ rec))
    return ([[0, 0, 0], [0.5, 0, 0], corner, [0, 0.5, 0], [0, 0, 0]], ["Γ", "X", "S", "Y", "Γ"],
            "centred rectangular" if same else "oblique")
