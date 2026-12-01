"""Toy polar crystals for tailwater.polar / tailwater.long_range tests.

A chain of cation-anion dimers along z in a square in-plane cell, one orbital per site: cation on-site
+delta, anion -delta, hopping t1 inside a dimer (spacing d1), t2 between dimers (spacing p - d1), t_xy
in-plane. One electron per dimer (valence: cation 1, anion 0) fills the lower, anion-like band. With
d1 != p/2 the chain is polar; in the ionic limit its formal polarization is (1 - d1/p) e/A.
"""
import numpy as np
from ase import Atoms

from tailwater.sparse import SparseHR

ZV = {"Na": 1.0, "Cl": 0.0, "K": 1.0, "Br": 0.0}


def chain(segments, periodic=True, a=3.0, p=4.0, delta=2.0, t1=1.5, t2=0.5, txy=0.3, vacuum=15.0, z0=None):
    """segments: [(n_dimers, d1, (cation, anion)), ...] stacked along z.

    periodic: the chain closes over the cell (superlattice / bulk); otherwise a slab with ``vacuum``
    and complete dimers (cation-terminated bottom, anion-terminated top)."""
    z0 = (0.5 if periodic else 0.5 * vacuum) if z0 is None else z0
    sym, zs, seg = [], [], []
    z = z0
    for k, (n, d1, (ca, an)) in enumerate(segments):
        for _ in range(n):
            sym += [ca, an]
            zs += [z, z + d1]
            seg += [k, k]
            z += p
    nd = len(zs) // 2
    Lz = nd * p + (0.0 if periodic else vacuum)
    cell = np.diag([a, a, Lz])
    pos = np.array([[0.0, 0.0, zz] for zz in zs])
    on = np.array([delta if i % 2 == 0 else -delta for i in range(len(zs))], float)
    rows, cols, Rs, vals = [], [], [], []
    for j in range(nd):
        c, x = 2 * j, 2 * j + 1
        rows.append(c); cols.append(x); Rs.append([0, 0, 0]); vals.append(-t1)
        if j + 1 < nd:
            rows.append(x); cols.append(c + 2); Rs.append([0, 0, 0]); vals.append(-t2)
        elif periodic:
            rows.append(x); cols.append(0); Rs.append([0, 0, 1]); vals.append(-t2)
    for i in range(len(zs)):
        for R in ([1, 0, 0], [0, 1, 0]):
            rows.append(i); cols.append(i); Rs.append(R); vals.append(-txy)
    hr = SparseHR(len(zs), on, rows, cols, np.array(Rs), np.array(vals, complex), cell=cell, positions=pos)
    atoms = Atoms(sym, positions=pos, cell=cell, pbc=True)
    return atoms, hr, np.array(seg)


def bulk(d1=1.2, species=("Na", "Cl"), **kw):
    return chain([(1, d1, species)], periodic=True, **kw)


def slab(n=8, d1=1.2, species=("Na", "Cl"), **kw):
    return chain([(n, d1, species)], periodic=False, **kw)
