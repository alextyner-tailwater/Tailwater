"""(private) Band-structure analysis kernels ported from the desktop app: effective masses and Fermi surfaces on a Tailwater H(R): orbital-projected ("fat") bands, effective masses, Fermi surfaces.

Conventions: fractional k in units of the reciprocal vectors of the structure's cell (as SparseHR.Hk takes it);
Cartesian k = f @ B with B = 2 pi A^-T (rows), in 1/Angstrom. Energies in eV with the Tailwater zero (E_F for metals,
VBM for gapped systems). The basis is orthonormal (Wannier), so the weight of orbital i in state n is |psi_ni|^2.
"""
from __future__ import annotations

import itertools

import numpy as np

HBAR2_OVER_ME = 7.619964      # hbar^2 / m_e in eV * Angstrom^2
SHELL_OF_SLOT = ["s"] * 2 + ["p"] * 6 + ["d"] * 10 + ["s′"] * 2 + ["p′"] * 6


from .hr import HkBatch as Hk, eig, fat_weights, orbital_table   # noqa: F401  (shared core)
from .conventions import recip  # noqa: F401


# ------------------------------------------------------------------ effective masses
def _periodic_dirs(vacuum_axes, cell):
    """Unit Cartesian directions spanning the periodic subspace (all of R^3 for bulk)."""
    A = np.asarray(cell, float)
    per = [a for a in range(3) if a not in set(vacuum_axes)]
    if len(per) == 3:
        return np.eye(3)
    Q, _ = np.linalg.qr(A[per].T)
    return Q.T


def find_extrema(hr, cell, vacuum_axes=(), n_grid=10, candidates=(), device="cpu"):
    """VBM / CBM of a gapped system (Tailwater zero = VBM). Returns dict or raises for a metal."""
    from scipy.optimize import minimize
    per = [a for a in range(3) if a not in set(vacuum_axes)]
    g = [np.arange(n_grid) / n_grid if a in per else np.zeros(1) for a in range(3)]
    ks = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    if len(candidates):
        ks = np.vstack([ks, np.asarray(candidates, float)])
    hk = Hk(hr)
    E = eig(hr, ks, hk=hk, device=device)
    nocc = np.sum(E <= 1e-3, axis=1)
    n = int(np.bincount(nocc).argmax())
    if n == 0 or n >= E.shape[1]:
        raise ValueError("No band gap around E = 0 (all states on one side).")
    vb, cb = E[:, n - 1], E[:, n]
    if vb.max() >= cb.min():
        raise ValueError(f"This system is metallic (band {n - 1} reaches {vb.max():+.3f} eV, band {n} "
                         f"dips to {cb.min():+.3f} eV): effective masses at band edges need a gap. "
                         "Click a point on the band structure to get the mass there.")
    out = {}
    for name, band, sign, i0 in (("VBM", n - 1, -1, int(vb.argmax())), ("CBM", n, 1, int(cb.argmin()))):
        best_k, best_e = ks[i0].copy(), float(E[i0, band])
        # refine from the grid point and from every candidate (high-symmetry points) of comparable energy
        starts = [ks[i0]] + [c for c, e in zip(ks[-len(candidates):] if len(candidates) else [],
                                               E[-len(candidates):, band] if len(candidates) else [])
                             if sign * (e - best_e) < 0.05]
        for k0 in starts:
            f = lambda x: sign * float(eig(hr, _embed(x, k0, per), hk=hk)[0, band])
            r = minimize(f, np.asarray(k0)[per], method="Nelder-Mead",
                         options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000))
            if sign * r.fun < sign * best_e - 1e-9:
                best_e, best_k = sign * r.fun, _embed(r.x, k0, per)[0]
        best_k = np.where(np.abs(best_k - np.round(best_k)) < 1e-5, np.round(best_k), best_k)
        out[name] = dict(k=_reduce(best_k).tolist(), band=band, energy=best_e)
    out["gap"] = out["CBM"]["energy"] - out["VBM"]["energy"]
    out["n_occ"] = n
    return out


def _embed(x, k0, per):
    k = np.array(k0, float)
    k[per] = x
    return k[None, :]


def _reduce(k):
    k = np.asarray(k, float) % 1.0
    return np.where(k > 0.5 + 1e-9, k - 1.0, k)


def masses_at(hr, cell, kf, band, vacuum_axes=(), directions=(), h=0.008, degen_tol=2e-3, device="cpu"):
    """Effective masses (units of m_e) of `band` at fractional k.

    - directional masses: E(k + t u), t in {0, +-h, +-2h} (1/A), parabola fit, for every band of the degenerate
      manifold that contains `band` (heavy / light holes come out separately);
    - mass tensor: finite-difference Hessian in the periodic Cartesian subspace (non-degenerate band only),
      principal masses and directions, plus DOS and conductivity averages."""
    B = recip(cell)
    Binv = np.linalg.inv(B)
    k0 = np.asarray(kf, float)
    hk = Hk(hr)
    e0 = eig(hr, k0, hk=hk)[0]
    manifold = [b for b in range(len(e0)) if abs(e0[b] - e0[band]) < degen_tol]
    U = _periodic_dirs(vacuum_axes, cell)
    proj = lambda v: (np.asarray(v, float) @ U.T) @ U                       # project onto periodic subspace
    # crystal directions: toward each high-symmetry point (nearest periodic image), then the reciprocal axes
    cand = []
    for lbl, kt in directions:
        d = np.asarray(kt, float) - k0
        imgs = [d + np.array(n) for n in itertools.product((-1, 0, 1), repeat=3)]
        d = min(imgs, key=lambda x: np.linalg.norm(x @ B))
        if np.linalg.norm(d @ B) > 1e-4:
            cand.append((f"→ {lbl}", proj(d @ B)))
    cand += [(f"{n}*", proj(B[i])) for i, n in enumerate("abc")]
    seen, uniq = [], []
    for lbl, v in cand:
        nv = np.linalg.norm(v)
        if nv < 1e-6:
            continue
        v = v / nv
        if any(abs(abs(v @ s) - 1) < 1e-6 for s in seen):
            continue
        seen.append(v)
        uniq.append((lbl, v))
    # Bands of the manifold, grouped: an even manifold at a time-reversal-invariant point is made of Kramers
    # pairs; averaging each pair removes the linear (Rashba-like) splitting a slightly non-centrosymmetric model
    # gives them, which would otherwise put a cusp at k0 and ruin the second derivative.
    lo, hi = min(manifold), max(manifold)
    if len(manifold) % 2 == 0:
        groups_ = [list(range(b, b + 2)) for b in range(lo, hi + 1, 2)]
    else:
        groups_ = [[b] for b in range(lo, hi + 1)]

    def Eg(kpts):
        E = eig(hr, kpts, hk=hk, device=device)
        return np.stack([E[:, g].mean(1) for g in groups_], 1)

    ts = np.array([-2, -1, 0, 1, 2]) * h
    kpts = np.array([k0 + (t * u) @ Binv for _, u in uniq for t in ts])
    E = Eg(kpts).reshape(len(uniq), len(ts), -1)
    directional = []
    for (lbl, u), Ed in zip(uniq, E):
        row = dict(direction=lbl, cart=np.round(u, 4).tolist(), masses=[])
        for gi, g in enumerate(groups_):
            c2, c1, c0 = np.polyfit(ts, Ed[:, gi], 2)
            m = HBAR2_OVER_ME / (2 * c2) if abs(c2) > 1e-9 else np.inf
            row["masses"].append(dict(band=g[0] if len(g) == 1 else g, m=float(m), slope_eVA=float(c1)))
        directional.append(row)
    tensor = None
    if len(groups_) == 1:                      # one band, or one Kramers pair: the full mass tensor
        d = len(U)
        Hs = np.zeros((d, d))
        e00 = Eg(k0[None, :])[0, 0]
        pts = []
        for i in range(d):
            pts += [k0 + (h * U[i]) @ Binv, k0 - (h * U[i]) @ Binv]
            for j in range(i + 1, d):
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    pts.append(k0 + (h * (si * U[i] + sj * U[j])) @ Binv)
        Ev = Eg(np.array(pts))[:, 0]
        n = 0
        for i in range(d):
            Hs[i, i] = (Ev[n] - 2 * e00 + Ev[n + 1]) / h ** 2
            n += 2
            for j in range(i + 1, d):
                pp, pm, mp, mm = Ev[n:n + 4]
                Hs[i, j] = Hs[j, i] = (pp - pm - mp + mm) / (4 * h * h)
                n += 4
        w, v = np.linalg.eigh(Hs)
        m = np.array([HBAR2_OVER_ME / x if abs(x) > 1e-9 else np.inf for x in w])
        axes = (v.T @ U)
        fin = np.abs(m[np.isfinite(m)])
        tensor = dict(principal=[dict(m=float(mi), dir=np.round(a, 4).tolist()) for mi, a in zip(m, axes)],
                      m_dos=float(np.prod(fin) ** (1 / len(fin))) if len(fin) else None,
                      m_cond=float(len(fin) / np.sum(1 / fin)) if len(fin) else None,
                      saddle=bool(np.any(w > 0) and np.any(w < 0)))
    near = [dict(band=b, energy=float(e0[b])) for b in range(len(e0))
            if abs(e0[b] - e0[band]) < 0.15 and b not in manifold]
    warning = None
    if near:
        rel = ", ".join(f"{x['energy'] - e0[band]:+.3f}" for x in near[:6])
        warning = (f"{len(near)} other state(s) lie within 150 meV of this one at this k "
                   f"({rel} eV). If symmetry should make "
                   "them degenerate, the masses of the split bands are not physical.")
    return dict(k=np.round(k0, 6).tolist(), k_cart=np.round(k0 @ B, 4).tolist(), band=int(band),
                energy=float(e0[band]), degenerate_bands=manifold, directional=directional, tensor=tensor,
                nearby=near, warning=warning)


def unique_masses(row, rel=0.01):
    """Collapse Kramers-degenerate copies: distinct masses along one direction."""
    out = []
    for m in row["masses"]:
        if not any(abs(m["m"] - o["m"]) <= rel * max(abs(o["m"]), 1e-9) for o in out):
            out.append(m)
    return out


# ------------------------------------------------------------------ Brillouin zone and Fermi surfaces
def _lattice_points(B, dim_axes):
    rng = [range(-2, 3) if a in dim_axes else range(1) for a in range(3)]
    return np.array([np.array(n) @ B for n in itertools.product(*rng)])


def bz_edges(B, per):
    """Edges of the first Brillouin zone (Wigner-Seitz cell of B) in the periodic subspace, as polylines."""
    from scipy.spatial import Voronoi
    if len(per) == 3:
        P = _lattice_points(B, per)
        vor = Voronoi(P)
        o = int(np.argmin(np.linalg.norm(P, axis=1)))
        lines = []
        for (p, q), rv in zip(vor.ridge_points, vor.ridge_vertices):
            if o in (p, q) and -1 not in rv:
                poly = vor.vertices[rv]
                lines.append(np.vstack([poly, poly[:1]]).round(5).tolist())
        return lines
    if len(per) == 2:
        b1, b2 = B[per[0]], B[per[1]]
        e1 = b1 / np.linalg.norm(b1)
        e2 = b2 - (b2 @ e1) * e1
        e2 /= np.linalg.norm(e2)
        P2 = np.array([[(i * b1 + j * b2) @ e1, (i * b1 + j * b2) @ e2] for i in range(-2, 3) for j in range(-2, 3)])
        vor = Voronoi(P2)
        o = int(np.argmin(np.linalg.norm(P2, axis=1)))
        reg = vor.regions[vor.point_region[o]]
        poly = vor.vertices[reg]
        ang = np.arctan2(poly[:, 1], poly[:, 0])
        poly = poly[np.argsort(ang)]
        poly3 = np.array([x * e1 + y * e2 for x, y in poly])
        return [np.vstack([poly3, poly3[:1]]).round(5).tolist()]
    return []


def in_ws(K, B, per):
    """Mask of Cartesian points inside the first Brillouin zone (closer to Gamma than to any G)."""
    G = _lattice_points(B, per)
    G = G[np.linalg.norm(G, axis=1) > 1e-9]
    return np.all(K @ G.T <= 0.5 * np.sum(G * G, axis=1)[None, :] + 1e-9, axis=1)


# 6 tetrahedra per cube (corner indices of the unit cube, bit order x,y,z)
_TETS = np.array([[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]])
_CORNERS = np.array([[(c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)])


def _march_tets(V, level, attr=None):
    """Marching tetrahedra on a periodic grid V[n0, n1, n2] (index space). Returns (verts, faces, attr_at_verts)."""
    n = V.shape
    I = np.stack(np.meshgrid(*[np.arange(m) for m in n], indexing="ij"), -1).reshape(-1, 3)
    vals = np.stack([V[tuple(((I + c) % n).T)] for c in _CORNERS], 1)            # (Ncube, 8)
    att = None if attr is None else np.stack([attr[tuple(((I + c) % n).T)] for c in _CORNERS], 1)
    tris, tatt = [], []
    for tet in _TETS:
        v = vals[:, tet] - level
        pos = I[:, None, :] + _CORNERS[tet][None, :, :]                          # (Ncube, 4, 3)
        a = None if att is None else att[:, tet]
        inside = v < 0
        cnt = inside.sum(1)
        for case in (1, 3):                                                       # one vertex isolated
            m = cnt == case
            if not m.any():
                continue
            iso_in = inside[m] if case == 1 else ~inside[m]
            lone = iso_in.argmax(1)
            others = np.array([[j for j in range(4) if j != l] for l in range(4)])[lone]
            pts, ats = [], []
            for o in range(3):
                p0, p1 = lone, others[:, o]
                v0, v1 = v[m, p0], v[m, p1]
                t = (v0 / (v0 - v1))[:, None]
                rows = np.arange(m.sum())
                pts.append(pos[m][rows, p0] + t * (pos[m][rows, p1] - pos[m][rows, p0]))
                if a is not None:
                    ats.append(a[m][rows, p0] + t[:, 0] * (a[m][rows, p1] - a[m][rows, p0]))
            tris.append(np.stack(pts, 1))
            if a is not None:
                tatt.append(np.stack(ats, 1))
        m = cnt == 2                                                              # quad -> 2 triangles
        if m.any():
            order = np.argsort(~inside[m], axis=1, kind="stable")                # inside first
            i0, i1, o0, o1 = order.T
            rows = np.arange(m.sum())
            P, Vv = pos[m], v[m]
            A_ = None if a is None else a[m]

            def cut(p, q):
                t = (Vv[rows, p] / (Vv[rows, p] - Vv[rows, q]))[:, None]
                pt = P[rows, p] + t * (P[rows, q] - P[rows, p])
                at = None if A_ is None else A_[rows, p] + t[:, 0] * (A_[rows, q] - A_[rows, p])
                return pt, at
            (q0, a0), (q1, a1), (q2, a2), (q3, a3) = cut(i0, o0), cut(i0, o1), cut(i1, o1), cut(i1, o0)
            tris += [np.stack([q0, q1, q2], 1), np.stack([q0, q2, q3], 1)]
            if a is not None:
                tatt += [np.stack([a0, a1, a2], 1), np.stack([a0, a2, a3], 1)]
    if not tris:
        return np.zeros((0, 3, 3)), None
    return np.concatenate(tris), (np.concatenate(tatt) if tatt else None)


def fermi_surface(hr, cell, vacuum_axes=(), n=24, e_level=0.0, color="band", device="cpu", max_bands=12,
                  progress=print, kramers_tol=0.02):
    """Bands crossing e_level, as triangle meshes (3D) or contour segments (2D) clipped to the first BZ."""
    per = [a for a in range(3) if a not in set(vacuum_axes)]
    if len(per) < 2:
        raise ValueError("A Fermi surface needs at least two periodic directions (this system is a "
                         f"{'wire' if len(per) == 1 else 'cluster'}).")
    B = recip(cell)
    g = [np.arange(n) / n if a in per else np.zeros(1) for a in range(3)]
    shape = [len(x) for x in g]
    ks = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    progress(f"Fermi surface: {len(ks)} k-points, {hr.num_wann} orbitals, level {e_level:+.3f} eV")
    E = eig(hr, ks, device=device).reshape(*shape, -1)
    cross = [b for b in range(E.shape[-1]) if E[..., b].min() < e_level < E[..., b].max()]
    # spinor basis: a Kramers partner identical everywhere is the same sheet twice
    split = {b: float(np.max(np.abs(E[..., b] - E[..., b - 1]))) for b in cross if b - 1 in cross}
    spin2 = [b for b, d in split.items() if d < kramers_tol]
    if spin2:
        progress(f"  {len(spin2)} Kramers-degenerate partner band(s) drawn once")
        cross = [b for b in cross if b not in spin2]
    if not cross:
        raise ValueError(f"No band crosses {e_level:+.3f} eV: there is no Fermi surface at this level "
                         "(an insulator, or the level is in a gap).")
    if len(cross) > max_bands:
        progress(f"  {len(cross)} bands cross; showing the {max_bands} closest to the level")
        cross = sorted(cross, key=lambda b: abs(np.median(E[..., b]) - e_level))[:max_bands]
        cross.sort()
    out = []
    Bp = B
    for b in cross:
        Eb = E[..., b]
        vel = None
        if color == "velocity":
            # |grad_k E| (eV A) from periodic central differences in fractional coordinates
            grads = []
            for a in range(3):
                if a in per:
                    grads.append((np.roll(Eb, -1, a) - np.roll(Eb, 1, a)) * n / 2)
                else:
                    grads.append(np.zeros_like(Eb))
            gf = np.stack(grads, -1)                                               # dE/df
            gc = gf @ np.linalg.inv(Bp).T                                          # dE/dk_cart
            vel = np.linalg.norm(gc, axis=-1)
        if len(per) == 3:
            # tile the periodic grid to [-1, 1) per axis so the Wigner-Seitz cell is fully covered
            T = np.tile(Eb, (2, 2, 2))
            Ta = None if vel is None else np.tile(vel, (2, 2, 2))
            tri, ta = _march_tets(T, e_level, Ta)
            tri = tri / n - 1.0                                                   # fractional
            cart = tri @ Bp
            keep = in_ws(cart.mean(1), Bp, per)
            cart = cart[keep]
            ta = None if ta is None else ta[keep]
            # share vertices (smooth shading, smaller payload)
            verts, inv = np.unique(np.round(cart.reshape(-1, 3), 5), axis=0, return_inverse=True)
            faces = inv.reshape(-1, 3)
            ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
            vattr = None
            if ta is not None:                    # per-vertex value: mean over the triangles that share it
                vattr = np.bincount(inv, weights=ta.ravel(), minlength=len(verts)) / np.maximum(
                    np.bincount(inv, minlength=len(verts)), 1)
            out.append(dict(band=int(b), kind="mesh", verts=verts.round(4).tolist(), faces=faces[ok].tolist(),
                            attr=None if vattr is None else vattr.round(4).tolist(), spin_pair=b + 1 in spin2,
                            spin_split_meV=round(1000 * split.get(b + 1, 0.0), 2) if b + 1 in spin2 else None))
        else:
            segs, sa = _march_2d(Eb.reshape([shape[a] for a in per]), e_level,
                                 None if vel is None else vel.reshape([shape[a] for a in per]))
            segs = segs / n - 1.0
            f3 = np.zeros(segs.shape[:-1] + (3,))
            f3[..., per[0]], f3[..., per[1]] = segs[..., 0], segs[..., 1]
            cart = f3 @ Bp
            keep = in_ws(cart.mean(1), Bp, per)
            out.append(dict(band=int(b), kind="lines", seg=cart[keep].round(4).reshape(-1, 6).tolist(),
                            attr=None if sa is None else sa[keep].round(4).tolist()))
        progress(f"  band {b}: {len(out[-1].get('faces', out[-1].get('seg')))} pieces")
    return dict(bands=out, bz=bz_edges(Bp, per), periodic=per, level=e_level,
                b=np.round(Bp, 5).tolist(), dim=len(per), color=color)


def _march_2d(V, level, attr=None):
    """Marching triangles on a periodic 2D grid tiled to [-1, 1): contour segments in index space."""
    n0, n1 = V.shape
    T = np.tile(V, (2, 2))
    Ta = None if attr is None else np.tile(attr, (2, 2))
    N0, N1 = T.shape
    I = np.stack(np.meshgrid(np.arange(N0), np.arange(N1), indexing="ij"), -1).reshape(-1, 2)
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    segs, sat = [], []
    for tri in ([0, 1, 2], [0, 2, 3]):
        P = I[:, None, :] + corners[tri][None]
        v = np.stack([T[tuple(((I + corners[c]) % [N0, N1]).T)] for c in tri], 1) - level
        a = None if Ta is None else np.stack([Ta[tuple(((I + corners[c]) % [N0, N1]).T)] for c in tri], 1)
        inside = v < 0
        cnt = inside.sum(1)
        m = (cnt == 1) | (cnt == 2)
        if not m.any():
            continue
        lone = np.where(cnt[m] == 1, inside[m].argmax(1), (~inside[m]).argmax(1))
        others = np.array([[1, 2], [0, 2], [0, 1]])[lone]
        rows = np.arange(m.sum())
        pts, ats = [], []
        for o in range(2):
            p, q = lone, others[:, o]
            t = (v[m][rows, p] / (v[m][rows, p] - v[m][rows, q]))[:, None]
            pts.append(P[m][rows, p] + t * (P[m][rows, q] - P[m][rows, p]))
            if a is not None:
                ats.append(a[m][rows, p] + t[:, 0] * (a[m][rows, q] - a[m][rows, p]))
        segs.append(np.stack(pts, 1))
        if a is not None:
            sat.append(np.stack(ats, 1).mean(1))
    if not segs:
        return np.zeros((0, 2, 2)), None
    return np.concatenate(segs), (np.concatenate(sat) if sat else None)
