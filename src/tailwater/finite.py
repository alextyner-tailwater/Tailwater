"""Supercells, open boundaries and defects, built directly on a Tailwater real-space H(R) (or on the structure alone).

Conventions (tailwater.SparseHR): a stored hop (val, i, j, R) is ``<i, 0|H|j, R>`` with R in units of the cell; only one
of each +-R pair is stored (the Hermitian conjugate is implied) and the R = 0 diagonal lives in `on_site`. H(k)
carries no orbital positions in the phase, so moving an orbital to another periodic image changes the R of its hops.

Tiling (exact): a supercell A' = M A (M an integer 3x3 matrix, rows = new vectors in units of the old ones) holds
N = ``|det M|`` copies of the cell, at the old-lattice translations t (coset representatives of Z^3 / M Z^3). A hop
from copy t of orbital i to orbital j in old cell t + R lands on copy t' of j in supercell n, where
t + R = t' + n M. Each atom copy is then wrapped into the supercell (fractional coordinates in [0, 1)), which shifts
the R of every hop it takes part in. The band structure of the result is the folded band structure of the parent,
to machine precision.

Open boundaries: hops that cross a supercell face along an "open" axis are dropped, which cuts the crystal exactly
at that face (a slab for one axis, a wire for two, a finite cluster for three). The geometric cell gets vacuum
along those axes so the rest of the GUI (k-paths, k-meshes, long-range analysis) treats the axis as non-periodic.

Defects on the Hamiltonian (instant, the parent's chemistry around the defect):
  vacancy: the atom's orbitals and all their hops are removed;
  on-site potential: a shift (eV) of every orbital of the chosen atoms;
  Anderson disorder: a random on-site shift, uniform in [-W/2, W/2], per atom.

Substitutions and interstitials change the orbital basis, so they need the model (recompute the Hamiltonian).
"""
from __future__ import annotations

import itertools

import numpy as np


# ------------------------------------------------------------------ supercell lattice bookkeeping

def _ase(atoms):
    """ASE Atoms for any structure the package accepts (ASE Atoms, pymatgen Structure, file path)."""
    if hasattr(atoms, "cell") and hasattr(atoms, "get_positions"):
        return atoms
    from .structure import to_ase
    return to_ase(atoms)

def coset_reps(M):
    """Integer old-cell translations t inside the supercell spanned by the rows of M (t M^-1 in [0, 1)^3)."""
    M = np.asarray(M, int)
    n = int(round(abs(np.linalg.det(M))))
    if n == 0:
        raise ValueError("The supercell matrix is singular.")
    corners = np.array(list(itertools.product((0, 1), repeat=3))) @ M
    lo, hi = corners.min(0), corners.max(0)
    grid = np.stack(np.meshgrid(*[np.arange(lo[a], hi[a] + 1) for a in range(3)], indexing="ij"), -1).reshape(-1, 3)
    f = grid @ np.linalg.inv(M)
    keep = np.all((f > -1e-9) & (f < 1 - 1e-9), axis=1)
    t = grid[keep]
    if len(t) != n:
        raise RuntimeError(f"coset enumeration found {len(t)} translations, expected {n}")
    return t


def _decompose(v, M, Minv):
    """v = t' + n M with t' a coset representative: returns (t', n)."""
    n = np.floor(v @ Minv + 1e-9).astype(np.int64)
    return v - n @ M, n


def _keys(t, base=1 << 20):
    t = np.asarray(t, np.int64) + base // 2
    return (t[..., 0] * base + t[..., 1]) * base + t[..., 2]


# ------------------------------------------------------------------ orbital <-> atom
def orbital_atoms(hr, atoms, tol=0.1):
    """Atom index of every orbital and the integer old-lattice shift that moves each orbital centre onto its atom."""
    atoms = _ase(atoms)
    if hr.positions is None:
        raise ValueError("This Hamiltonian carries no orbital positions; a supercell needs them "
                         "(use the .npz from Tailwater).")
    A = np.asarray(atoms.cell.array, float)
    Ainv = np.linalg.inv(A)
    P = atoms.get_positions()
    op = np.asarray(hr.positions, float)
    d = (op[:, None, :] - P[None, :, :]) @ Ainv
    shift = np.round(d)
    r = np.linalg.norm((d - shift) @ A, axis=2)
    atom = r.argmin(1)
    worst = r[np.arange(len(atom)), atom].max()
    if worst > tol:
        raise ValueError(f"Orbital centres do not sit on the atoms (worst {worst:.3f} A).")
    delta = -shift[np.arange(len(atom)), atom].astype(np.int64)     # orbital + delta A = atom position
    return atom, delta


def rehome(hr, atoms):
    """Same Hamiltonian with every orbital's home cell moved onto its atom (R -> R + delta_i - delta_j)."""
    atoms = _ase(atoms)
    from .sparse import SparseHR
    atom, delta = orbital_atoms(hr, atoms)
    Rs = hr.Rs + delta[hr.rows] - delta[hr.cols]
    pos = atoms.get_positions()[atom]
    return SparseHR(hr.num_wann, hr.on_site, hr.rows, hr.cols, Rs, hr.vals, cell=hr.cell, positions=pos), atom


# ------------------------------------------------------------------ the builder
def build(atoms, M, open_axes=(), vacuum=15.0, hr=None):
    """Supercell M of `atoms` (and of `hr` if given), with open boundaries along `open_axes` (supercell axes 0-2).

    Returns (new_atoms, new_hr or None, info). Atoms are ordered copy-major: atom k of copy c is index c*nat + k.
    """
    atoms = _ase(atoms)
    from ase import Atoms
    M = np.asarray(M, int).reshape(3, 3)
    A = np.asarray(atoms.cell.array, float)
    A2 = M @ A
    if np.linalg.det(A2) < 0:
        raise ValueError("The supercell matrix must keep a right-handed cell (positive determinant).")
    T = coset_reps(M)
    N, nat = len(T), len(atoms)
    A2inv = np.linalg.inv(A2)
    P = atoms.get_positions()
    pos = (P[None, :, :] + (T @ A)[:, None, :]).reshape(-1, 3)            # copy-major
    s = np.floor(pos @ A2inv + 1e-9).astype(np.int64)                     # wrap into the supercell
    pos = pos - s @ A2
    new = Atoms(numbers=np.tile(atoms.numbers, N), positions=pos, cell=A2, pbc=True)
    new_hr = None
    if hr is not None:
        new_hr = _tile_hr(hr, atoms, M, T, s.reshape(N, nat, 3), pos.reshape(N, nat, 3))
    info = dict(copies=N, atoms=len(new))
    open_axes = sorted(set(int(a) for a in open_axes))
    if open_axes:
        new, new_hr = open_boundaries(new, new_hr, open_axes, vacuum)
    info["open_axes"] = open_axes
    info["kind"] = {0: "bulk", 1: "slab", 2: "wire", 3: "cluster"}[len(open_axes)]
    return new, new_hr, info


def _tile_hr(hr, atoms, M, T, s_atoms, pos_atoms):
    from .sparse import SparseHR
    h, atom = rehome(hr, atoms)
    N, nw = len(T), h.num_wann
    Minv = np.linalg.inv(M)
    tkeys = _keys(T)
    order = np.argsort(tkeys)
    sk = tkeys[order]
    rows, cols, Rs, vals = [], [], [], []
    for c, t in enumerate(T):
        tp, n = _decompose(t[None, :] + h.Rs, M, Minv)
        idx = np.searchsorted(sk, _keys(tp))
        if not np.array_equal(sk[np.minimum(idx, len(sk) - 1)], _keys(tp)):
            raise RuntimeError("supercell decomposition failed")
        cp = order[idx]                                                    # copy index of the target
        # wrapping shifts: copy c of atom a moved by -s[c, a] supercells
        Rn = n + s_atoms[cp, atom[h.cols]] - s_atoms[c, atom[h.rows]]
        rows.append(c * nw + h.rows)
        cols.append(cp * nw + h.cols)
        Rs.append(Rn)
        vals.append(h.vals)
    opos = pos_atoms[:, atom, :].reshape(-1, 3)
    return SparseHR(N * nw, np.tile(h.on_site, N), np.concatenate(rows), np.concatenate(cols),
                    np.concatenate(Rs), np.concatenate(vals), cell=M @ np.asarray(atoms.cell.array, float),
                    positions=opos)


def open_boundaries(atoms, hr, open_axes, vacuum=15.0):
    """Drop hops crossing the faces of `open_axes` and pad the geometric cell with vacuum along them."""
    atoms = _ase(atoms)
    from .sparse import SparseHR
    A = np.asarray(atoms.cell.array, float).copy()
    P = atoms.get_positions()
    shift = np.zeros(3)
    for a in open_axes:
        o = [b for b in range(3) if b != a]
        nrm = np.cross(A[o[0]], A[o[1]])
        nrm /= np.linalg.norm(nrm)
        h = abs(A[a] @ nrm)
        z = P @ nrm
        span = z.max() - z.min()
        A[a] *= max(h, span + float(vacuum)) / h
        # centre the finite piece in its cell along this axis (a rigid shift along a: no hop changes)
        f = (P + shift) @ np.linalg.inv(A)
        shift += (0.5 - (f[:, a].max() + f[:, a].min()) / 2) * A[a]
    new = atoms.copy()
    new.set_cell(A, scale_atoms=False)
    new.positions = P + shift
    if hr is None:
        return new, None
    keep = np.all(hr.Rs[:, open_axes] == 0, axis=1)
    out = SparseHR(hr.num_wann, hr.on_site, hr.rows[keep], hr.cols[keep], hr.Rs[keep], hr.vals[keep],
                   cell=A, positions=None if hr.positions is None else hr.positions + shift)
    return new, out


# ------------------------------------------------------------------ defects
def orbital_atom_index(hr, atoms):
    return orbital_atoms(hr, atoms)[0]


def _plane_basis(atoms, axis):
    """Orthonormal (u, v) spanning the plane perpendicular to supercell axis `axis` (for prism cross-sections)."""
    A = np.asarray(atoms.cell.array)
    n = A[axis] / np.linalg.norm(A[axis])
    u = A[(axis + 1) % 3] - (A[(axis + 1) % 3] @ n) * n
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    return n, u, v


def _center_cart(atoms, center):
    """center: 'auto' (atom centroid) or fractional [x, y, z] of the supercell; returns a cartesian point."""
    A = np.asarray(atoms.cell.array)
    if center in (None, "auto"):
        return atoms.get_positions().mean(0)
    return np.asarray(center, float) @ A


def region_keep_mask(atoms, region):
    """Boolean mask of the atoms kept by a geometric region (pybinding-style shape cut). region:
       {shape: 'cylinder'|'sphere'|'polygon', axis, radius, center, vertices, margin}. A 'cylinder'/'polygon'
       is a prism along `axis` (that axis is left intact; the perpendicular cross-section is the shape); a
       'sphere' is a finite dot. Positions are compared in the atoms' own cartesian frame."""
    shape = region.get("shape", "none")
    if shape in (None, "none", ""):
        return np.ones(len(atoms), bool)
    pos = atoms.get_positions()
    c = _center_cart(atoms, region.get("center", "auto"))
    margin = float(region.get("margin", 0.0))
    if shape == "sphere":
        return np.linalg.norm(pos - c, axis=1) <= float(region["radius"]) + margin
    axis = int(region.get("axis", 2))
    n, u, v = _plane_basis(atoms, axis)
    d = pos - c
    pu = d @ u
    pv = d @ v
    if shape == "cylinder":
        return np.hypot(pu, pv) <= float(region["radius"]) + margin
    if shape == "polygon":
        verts = np.asarray(region["vertices"], float)        # (K, 2) in Angstrom, in the (u, v) plane about the centre
        if len(verts) < 3:
            raise ValueError("A polygon cross-section needs at least three vertices.")
        inside = np.zeros(len(atoms), bool)                  # ray-casting point-in-polygon
        x, y = pu, pv
        K = len(verts)
        for i in range(K):
            x0, y0 = verts[i]
            x1, y1 = verts[(i + 1) % K]
            cond = ((y0 > y) != (y1 > y))
            xint = np.where(cond, x0 + (y - y0) * (x1 - x0) / np.where(y1 != y0, y1 - y0, 1), -np.inf)
            inside ^= cond & (x < xint)
        return inside
    raise ValueError(f"unknown region shape {shape!r}")


def cut_region(atoms, hr, region):
    """Keep only the atoms inside `region` (and their orbitals/hops). Returns (atoms, hr, n_removed)."""
    atoms = _ase(atoms)
    keep = region_keep_mask(atoms, region)
    remove = np.where(~keep)[0]
    if len(remove) == 0:
        return atoms, hr, 0
    if keep.sum() == 0:
        raise ValueError("The shape removed every atom; enlarge the radius/polygon or move the centre.")
    new, new_hr = remove_atoms(atoms, hr, remove)
    return new, new_hr, int(len(remove))


def remove_atoms(atoms, hr, remove):
    """Vacancies: delete atoms (and, if given, their orbitals and every hop that touches them)."""
    atoms = _ase(atoms)
    from .sparse import SparseHR
    remove = sorted(set(int(i) for i in remove))
    keep_at = np.setdiff1d(np.arange(len(atoms)), remove)
    new = atoms[keep_at]
    if hr is None:
        return new, None
    oa = orbital_atom_index(hr, atoms)
    keep_orb = ~np.isin(oa, remove)
    remap = -np.ones(hr.num_wann, np.int64)
    remap[keep_orb] = np.arange(int(keep_orb.sum()))
    k = keep_orb[hr.rows] & keep_orb[hr.cols]
    out = SparseHR(int(keep_orb.sum()), hr.on_site[keep_orb], remap[hr.rows[k]], remap[hr.cols[k]], hr.Rs[k],
                   hr.vals[k], cell=hr.cell, positions=None if hr.positions is None else hr.positions[keep_orb])
    return new, out


def shift_onsite(hr, atoms, shifts):
    """shifts: {atom index: eV}. Adds the shift to every orbital of those atoms."""
    atoms = _ase(atoms)
    from .sparse import SparseHR
    oa = orbital_atom_index(hr, atoms)
    per_atom = np.zeros(len(atoms))
    for i, v in shifts.items():
        per_atom[int(i)] += float(v)
    return SparseHR(hr.num_wann, hr.on_site + per_atom[oa], hr.rows, hr.cols, hr.Rs, hr.vals, cell=hr.cell,
                    positions=hr.positions)


def anderson(hr, atoms, W, seed=0, species=None):
    """Random on-site energy per atom, uniform in [-W/2, W/2] (optionally only on some species)."""
    atoms = _ase(atoms)
    rng = np.random.default_rng(int(seed))
    v = rng.uniform(-W / 2, W / 2, len(atoms))
    if species:
        sym = np.array(atoms.get_chemical_symbols())
        v[~np.isin(sym, list(species))] = 0.0
    return shift_onsite(hr, atoms, dict(enumerate(v))), v


def substitute(atoms, changes):
    """Structure-only: {atom index: element}. The Hamiltonian must be recomputed with the model."""
    atoms = _ase(atoms)
    from ase.data import atomic_numbers
    new = atoms.copy()
    for i, el in changes.items():
        if el not in atomic_numbers:
            raise ValueError(f"Unknown element {el!r}.")
        new.numbers[int(i)] = atomic_numbers[el]
    return new


def add_atoms(atoms, additions):
    """Structure-only interstitials / adatoms: [(element, [x, y, z] fractional)]."""
    atoms = _ase(atoms)
    from ase import Atom
    new = atoms.copy()
    A = np.asarray(new.cell.array)
    for el, f in additions:
        new.append(Atom(el, np.asarray(f, float) @ A))
    return new


def min_distance_to(atoms, i):
    """Shortest distance from atom i to any other atom (periodic images included), for overlap warnings."""
    d = atoms.get_distances(i, [j for j in range(len(atoms)) if j != i], mic=True)
    return float(d.min()) if len(d) else np.inf
