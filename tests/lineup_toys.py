"""Toy heterostructure Hamiltonians with a planted, exactly known gauge drift — test fixtures
for tailwater.lineup.

Lattice: simple cubic, spacing ``a``, one orbital per site, nearest-neighbour hopping ``t``
everywhere (also across interfaces).

* metal ``M`` — single band, on-site 0: half filled, so E_F = 0 (the model-zero convention).
* ionic insulator — rock-salt sublattices with on-sites ``c + delta`` (cation) and
  ``c - delta`` (anion); bands ``c +- sqrt(delta^2 + eps_k^2)`` with ``eps_k`` spanning 0, so the
  valence-band top is exactly ``c - delta`` and the gap ``2 delta``.
* covalent insulator ``D`` — the same two-sublattice model with one element (Si) on both.

Gauge drift, mimicking a nearsighted model: an insulator site at distance ``depth`` from the
nearest site of another material gets ``D * g(depth)`` added to its on-site energy, with
``g = 0`` for ``depth <= d0`` (the jointly referenced zone next to an interface) and
``g = 1 - exp(-(depth - d0) / lam)`` beyond, and ``D = -(c - delta)`` so that the interior
valence-band top relaxes to 0 — each material's own zero. The TRUE Hamiltonian has no drift;
a correct zero-field lineup must add ``-drift`` back (up to a constant when no metal fixes
the zero).
"""
import numpy as np
from ase import Atoms

from tailwater.sparse import SparseHR

MATERIALS = {
    "M": dict(kind="metal", el=("Cu", "Cu"), c=0.0, delta=0.0),
    "A": dict(kind="ionic", el=("Mg", "O"), c=0.8, delta=1.8),      # VB top -1.0, gap 3.6
    "B": dict(kind="ionic", el=("Ca", "S"), c=-0.4, delta=1.8),     # VB top -2.2
    "C": dict(kind="ionic", el=("Zn", "Se"), c=1.1, delta=1.6),     # VB top -0.5, gap 3.2
    "D": dict(kind="ionic", el=("Si", "Si"), c=0.3, delta=1.2),     # covalent, VB top -0.9, gap 2.4
}


def vb_top(name):
    m = MATERIALS[name]
    return m["c"] - m["delta"]


def build(shape, material_at, a=2.1, t=1.0, periodic=(True, True, True), vacuum=0.0,
          d0=4.5, lam=2.5, drift=True, perturb=None):
    """Return (atoms, hr_model, hr_true, info).

    shape : (nx, ny, nz) sites; material_at(i, j, k) -> material name or None (empty).
    periodic : hopping periodicity per axis (a non-periodic axis gets ``vacuum`` added to the cell).
    perturb : optional (material, near_material, value): add ``value`` to the jointly referenced
        zone of ``material`` next to ``near_material`` — an inconsistent (non-transitive) step.
    """
    nx, ny, nz = shape
    sites, mats, syms = [], [], []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                m = material_at(i, j, k)
                if m is None:
                    continue
                sites.append((i, j, k))
                mats.append(m)
                el = MATERIALS[m]["el"]
                syms.append(el[(i + j + k) % 2])
    sites = np.array(sites)
    n = len(sites)
    L = np.array([nx, ny, nz], float) * a
    cell = np.diag(L + np.array([0.0 if p else vacuum for p in periodic]))
    pos = (sites + 0.5) * a
    # depth of every site to the nearest site of another material (minimum image on periodic axes)
    mats = np.array(mats)
    d = pos[:, None, :] - pos[None, :, :]
    for ax in range(3):
        if periodic[ax]:
            d[..., ax] -= L[ax] * np.round(d[..., ax] / L[ax])
    r = np.linalg.norm(d, axis=2)
    other = mats[:, None] != mats[None, :]
    depth = np.where(other, r, np.inf).min(1)
    nearest = np.array([mats[np.where(other[i])[0][np.argmin(r[i][other[i]])]] if other[i].any() else None
                        for i in range(n)])
    on_true = np.zeros(n)
    drift_v = np.zeros(n)
    for s in range(n):
        m = MATERIALS[mats[s]]
        if m["kind"] == "ionic":
            on_true[s] = m["c"] + (m["delta"] if (sites[s].sum() % 2 == 0) else -m["delta"])
            if drift and np.isfinite(depth[s]):
                g = 0.0 if depth[s] <= d0 else 1.0 - np.exp(-(depth[s] - d0) / lam)
                drift_v[s] = -vb_top(mats[s]) * g
        if perturb is not None and mats[s] == perturb[0] and nearest[s] == perturb[1] and depth[s] <= d0:
            drift_v[s] += perturb[2]
    # nearest-neighbour hops, forward only (+x, +y, +z), periodic images via R
    index = {tuple(s): q for q, s in enumerate(sites)}
    rows, cols, Rs = [], [], []
    for q, (i, j, k) in enumerate(sites):
        for ax in range(3):
            nb = [i, j, k]
            nb[ax] += 1
            R = [0, 0, 0]
            if nb[ax] == shape[ax]:
                if not periodic[ax]:
                    continue
                nb[ax] = 0
                R[ax] = 1
            p = index.get(tuple(nb))
            if p is None:
                continue
            rows.append(q)
            cols.append(p)
            Rs.append(R)
    vals = -t * np.ones(len(rows), complex)
    hr_true = SparseHR(n, on_true, rows, cols, np.array(Rs), vals, cell=cell, positions=pos)
    hr_model = SparseHR(n, on_true + drift_v, rows, cols, np.array(Rs), vals, cell=cell, positions=pos)
    atoms = Atoms(syms, positions=pos, cell=cell, pbc=True)
    info = dict(material=mats, drift=drift_v, depth=depth, nearest=nearest, on_true=on_true)
    return atoms, hr_model, hr_true, info


# ---- the geometries used by the tests / the validation script ----
def slab(n_metal=4, n_a=8, n_b=8, nxy=4, **kw):
    """M | A | B | vacuum, periodic in-plane."""
    def mat(i, j, k):
        if k < n_metal:
            return "M"
        if k < n_metal + n_a:
            return "A"
        return "B"
    return build((nxy, nxy, n_metal + n_a + n_b), mat, periodic=(True, True, False), vacuum=12.0, **kw)


def superlattice(n=8, nxy=4, **kw):
    """A | B | C, periodic along z: a closed loop of three interfaces, no metal."""
    def mat(i, j, k):
        return "ABC"[k // n]
    return build((nxy, nxy, 3 * n), mat, **kw)


def mim(n_metal=4, n_a=10, nxy=4, **kw):
    """M | A | M (periodic): one insulator between two contacts."""
    def mat(i, j, k):
        return "A" if n_metal <= k < n_metal + n_a else "M"
    return build((nxy, nxy, 2 * n_metal + n_a), mat, **kw)


def nanowire(nxy=8, nz=4, radius=3.2, shell="A", **kw):
    """Metal core wire along z in an insulating shell (square array of wires)."""
    c = (nxy - 1) / 2.0

    def mat(i, j, k):
        return "M" if np.hypot(i - c, j - c) * 2.1 <= radius else shell
    return build((nxy, nxy, nz), mat, **kw)


def inclusion(n=8, radius=3.2, matrix="B", **kw):
    """Metal particle embedded in an insulating matrix (3D periodic)."""
    c = (n - 1) / 2.0

    def mat(i, j, k):
        return "M" if np.sqrt((i - c) ** 2 + (j - c) ** 2 + (k - c) ** 2) * 2.1 <= radius else matrix
    return build((n, n, n), mat, **kw)


def slab_minority_anions(n_imp=2, eps=-4.0, a=2.1, **kw):
    """M | A | D with ``n_imp`` sites of the covalent insulator D, in its second layer from A (inside the
    jointly referenced zone, so they carry no planted drift), relabelled O and given the on-site ``eps``
    in both models: a few interfacial anions (an O bridging a substrate Si-Si bond) whose band sits
    eV away from the host's."""
    def mat(i, j, k):
        return "M" if k < 4 else ("A" if k < 12 else "D")
    atoms, hm, ht, info = build((4, 4, 20), mat, a=a, periodic=(True, True, False), vacuum=12.0, **kw)
    layer = np.round(atoms.positions[:, 2] / a - 0.5).astype(int)
    imp = np.where(layer == 13)[0][:n_imp]
    sym = atoms.get_chemical_symbols()
    for q in imp:
        sym[q] = "O"
    atoms.set_chemical_symbols(sym)
    for h in (hm, ht):
        on = np.array(h.on_site, float)
        on[imp] = eps
        h.on_site = on
    info["on_true"][imp] = eps
    info["impurities"] = imp
    return atoms, hm, ht, info


def slab_interface_chemistry(dv=0.8, **kw):
    """M | A | B with ``dv`` added to the first A plane at the A|B interface in BOTH models: interface
    chemistry (a sub-oxide plane, an interface dipole layer) that the model gets right and a lineup must keep."""
    atoms, hm, ht, info = slab(**kw)
    sel = np.where((info["material"] == "A") & (info["nearest"] == "B") & (info["depth"] < 1.05 * 2.1))[0]
    for h in (hm, ht):
        on = np.array(h.on_site, float)
        on[sel] += dv
        h.on_site = on
    info["on_true"][sel] += dv
    info["chemistry"] = sel
    return atoms, hm, ht, info


def patchy_superlattice(n=6, nxy=6):
    """A | B, periodic along z, whose A|B boundary touches only at two isolated B sites, far enough apart that their
    contacts do not touch (two contact patches on one plane); the B|A boundary across the cell edge is a full plane.
    Use ``labels=info["material"]``: an isolated site bonded to both materials has no unambiguous chemistry."""
    def mat(i, j, k):
        if k < n:
            return "A"
        if k == n:
            return "B" if (i, j) in ((0, 0), (nxy // 2, nxy // 2)) else None
        return "B"
    return build((nxy, nxy, 2 * n + 1), mat)
