"""Static Hubbard U + V (extended Dudarev) on a Tailwater Hamiltonian — the Hubbard U + V tab.

    r = run(hr, structure=atoms, U={"Mn": 4.76}, V=[{"pair": "Mn-O", "V": 2.5, "cutoff": 2.5}], mesh=4)
    r.summary(); r.hr          # corrected SparseHR (on-site U potentials + inter-site V hoppings), None if not converged

Fixed-H0 periodic mean field, the spinor form of Eq. 2 of Timrov et al. (DOI 10.1039/D3CP00419H):

    E_U = sum_I U_I/2 Tr(n_I - n_I^2)          (full d shell of each site of an element in U)
    E_V = -sum_b V_b ||n_b||_F^2               (each undirected I-J(R) bond within the cutoff, counted once)

with n_b = sum_k w_k rho_IJ(k) e^{-2 pi i k.R}. The potentials are P_I = U_I (1/2 - n_I) and T_b = -V_b n_b;
T_b is added to H_IJ(R) (and its conjugate to H_JI(-R)). V has its direct Hartree part subtracted, as in the
extended DFT+U+V functional. The self-consistent point is found by minimising the auxiliary-potential free energy
(analytic gradient, L-BFGS-B). Not charge-self-consistent DFT+U+V, not screened U/V, not DMFT.

Hubbard manifolds: the d shell (slots 8..17) of an element when its basis has a complete one, else its p shell
(slots 2..7), else its s shell. U acts only on d shells.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, minimize
from scipy.special import expit, xlogy

from .hr import as_hr, basis_of, default_electrons

__all__ = ["run", "HubbardUVResult", "UVSolver", "HermitianCoordinates", "time_even", "find_bonds", "manifold",
           "add_uv_correction", "parse_pairs"]

D_SLOTS, P_SLOTS, S_SLOTS = list(range(8, 18)), list(range(2, 8)), [0, 1]


def time_even(a):
    """Time-reversal-even part of a (stack of) spinor block(s) (spin inner, even dimensions)."""
    ji = np.kron(np.eye(a.shape[-2] // 2), [[0., 1.], [-1., 0.]])
    jj = np.kron(np.eye(a.shape[-1] // 2), [[0., 1.], [-1., 0.]])
    return .5 * (a + ji @ a.conj() @ jj.T)


class HermitianCoordinates:
    """Real coordinates of a list of Hermitian matrices (diagonal, Re and Im of the upper triangle)."""

    def __init__(self, sizes):
        self.sizes = list(sizes)

    def pack(self, matrices, gradient=False):
        values = []
        for m in matrices:
            i, j = np.triu_indices(len(m), 1)
            s = 2 if gradient else 1
            values.extend([m.diagonal().real, s * m[i, j].real, s * m[i, j].imag])
        return np.concatenate(values) if values else np.zeros(0)

    def unpack(self, vector):
        out, start = [], 0
        for size in self.sizes:
            i, j = np.triu_indices(size, 1)
            c = len(i)
            m = np.diag(vector[start:start + size]).astype(complex)
            start += size
            m[i, j] = vector[start:start + c] + 1j * vector[start + c:start + 2 * c]
            start += 2 * c
            m[j, i] = m[i, j].conj()
            out.append(m)
        if start != len(vector):
            raise ValueError("Hermitian coordinate size mismatch")
        return out


class UVSolver:
    """Fixed-H0 U+V mean field on a k-mesh.

    h0 (nk, n, n); onsite: d-shell orbital indices (ns, m) and u (ns,); groups: bond groups of equal block shape,
    each dict(i=(nb, ni), j=(nb, nj), R=(nb, 3), v=(nb,)). Every spinor eigenstate holds one electron."""

    def __init__(self, h0, kpoints, d_indices, u, groups, nelectrons, kT=0.025, tr=True):
        self.h0 = np.asarray(h0, complex)
        self.kpoints = np.asarray(kpoints, float)
        self.di = np.asarray(d_indices, int).reshape(len(d_indices), -1) if len(d_indices) else np.zeros((0, 10), int)
        self.u = np.asarray(u, float).reshape(-1)
        if len(self.u) != len(self.di) or np.any(self.u <= 0):
            raise ValueError("Every U site needs U > 0")
        self.groups = []
        for g in groups:
            bi, bj = np.asarray(g["i"], int), np.asarray(g["j"], int)
            R, v = np.asarray(g["R"], int).reshape(-1, 3), np.asarray(g["v"], float).reshape(-1)
            if np.any(v <= 0):
                raise ValueError("Every V bond needs V > 0")
            self.groups.append(dict(i=bi, j=bj, R=R, v=v, shape=(len(bi), bi.shape[1], bj.shape[1]),
                                    ij=(bi[:, :, None], bj[:, None, :]), ji=(bj[:, :, None], bi[:, None, :]),
                                    phase=np.exp(2j * np.pi * (self.kpoints @ R.T))))
        if not len(self.di) and not self.groups:
            raise ValueError("Nothing to correct: give U on a d shell or a V pair with bonds")
        self.ne, self.kt, self.tr = int(nelectrons), float(kT), bool(tr)
        self.coords = HermitianCoordinates([self.di.shape[1]] * len(self.di))
        self.nonsite = len(self.di) * self.di.shape[1] ** 2
        self.ui = (self.di[:, :, None], self.di[:, None, :])

    # -- coordinates
    def pack(self, p, ts, gradient=False):
        parts = [self.coords.pack(list(p), gradient=gradient)]
        for t in ts:
            parts += [t.real.ravel(), t.imag.ravel()]
        return np.concatenate(parts)

    def unpack(self, x):
        p = np.array(self.coords.unpack(x[:self.nonsite])) if len(self.di) else np.zeros((0, 10, 10), complex)
        ts, off = [], self.nonsite
        for g in self.groups:
            n = int(np.prod(g["shape"]))
            ts.append((x[off:off + n] + 1j * x[off + n:off + 2 * n]).reshape(g["shape"]))
            off += 2 * n
        if self.tr:
            p = time_even(p) if len(p) else p
            ts = [time_even(t) for t in ts]
        return p, ts

    # -- physics
    def correction(self, p, ts, k):
        a = np.zeros(self.h0.shape[1:], complex)
        if len(self.di):
            a[self.ui] = p
        for g, t in zip(self.groups, ts):
            b = t * np.exp(2j * np.pi * (g["R"] @ k))[:, None, None]
            np.add.at(a, g["ij"], b)                        # keeps several images/pairs on one matrix element
            np.add.at(a, g["ji"], b.conj().transpose(0, 2, 1))
        return a

    def density(self, p, ts):
        es, cs = [], []
        for h, k in zip(self.h0, self.kpoints):
            e, c = eigh(h + self.correction(p, ts, k), check_finite=False, driver="evd")
            es.append(e)
            cs.append(c)
        es = np.array(es)
        nk = len(es)
        mu = brentq(lambda m: expit((m - es) / self.kt).sum() / nk - self.ne, float(es.min() - 10),
                    float(es.max() + 10), xtol=1e-12)
        f = expit((mu - es) / self.kt)
        rd = np.zeros((len(self.di), self.di.shape[1], self.di.shape[1]), complex)
        rbs = [np.zeros(g["shape"], complex) for g in self.groups]
        for ik, (c, occ) in enumerate(zip(cs, f)):
            rho = (c * occ[None, :]) @ c.conj().T
            if len(self.di):
                rd += rho[self.ui] / nk
            for g, rb in zip(self.groups, rbs):
                rb += rho[g["ij"]] * g["phase"][ik].conj()[:, None, None] / nk
        rd = .5 * (rd + rd.conj().transpose(0, 2, 1))
        entropy = -np.sum(xlogy(f, f) + xlogy(1 - f, 1 - f)) / nk
        info = dict(mu_eV=float(mu), electron_count=float(f.sum() / nk),
                    noninteracting_free_energy_eV=float(np.sum(f * es) / nk - self.kt * entropy))
        return rd, rbs, es, info

    def objective(self, x):
        p, ts = self.unpack(x)
        rd, rbs, es, info = self.density(p, ts)
        m = self.di.shape[1]
        uu = self.u[:, None, None]
        ru = uu * (.5 * np.eye(m) - rd) - p
        rvs = [-g["v"][:, None, None] * rb - t for g, rb, t in zip(self.groups, rbs, ts)]
        amax = lambda xs: max([float(np.max(np.abs(a))) for a in xs if a.size] or [0.])
        full = amax([ru] + rvs)
        if self.tr:
            ru = time_even(ru) if len(ru) else ru
            rvs = [time_even(r) for r in rvs]
        residual = amax([ru] + rvs)
        F = info["noninteracting_free_energy_eV"]
        value = F + float(np.sum(np.abs(p) ** 2 / (2 * uu))) - .5 * float(np.trace(p, axis1=1, axis2=2).real.sum()) \
            + float(np.sum(self.u)) * m / 8
        value += sum(float(np.sum(np.abs(t) ** 2 / g["v"][:, None, None])) for g, t in zip(self.groups, ts))
        grad = self.pack(-ru / uu, [-2 * r / g["v"][:, None, None] for g, r in zip(self.groups, rvs)], gradient=True)
        eu = float(np.sum(.5 * self.u * (np.trace(rd, axis1=1, axis2=2).real
                                         - np.einsum("sab,sab->s", rd.conj(), rd).real)))
        ev = -sum(float(np.sum(g["v"] * np.sum(np.abs(rb) ** 2, axis=(1, 2)))) for g, rb in zip(self.groups, rbs))
        physical = F - float(np.vdot(rd, p).real) - 2 * sum(float(np.vdot(rb, t).real) for rb, t in zip(rbs, ts)) \
            + eu + ev
        ne = self.ne
        sep = float(es[:, ne].min() - es[:, ne - 1].max()) if ne < es.shape[1] else float("nan")
        info.update(auxiliary_free_energy_eV=float(value), model_free_energy_eV=float(physical),
                    onsite_energy_eV=eu, intersite_energy_eV=ev, residual_potential_eV=residual,
                    full_residual_eV=full, gap_eV=max(0., sep), signed_separation_eV=sep)
        return float(value), grad, dict(p=p, t=ts, rd=rd, rb=rbs, eigenvalues=es, **info)

    def initial(self, seed_eV=0.0):
        """One Picard step from H0 (P = U(1/2 - n0), T = -V n0); seed_eV > 0 adds a ferromagnetic kick on the d
        shells (needs tr=False)."""
        p0 = np.zeros((len(self.di), self.di.shape[1], self.di.shape[1]), complex)
        t0 = [np.zeros(g["shape"], complex) for g in self.groups]
        rd, rbs, _, _ = self.density(p0, t0)
        m = self.di.shape[1]
        p = self.u[:, None, None] * (.5 * np.eye(m) - rd)
        if seed_eV and len(p):
            p = p - .5 * seed_eV * np.kron(np.eye(m // 2), np.diag([1., -1.]))[None]
        return p, [-g["v"][:, None, None] * rb for g, rb in zip(self.groups, rbs)]

    def solve(self, p=None, ts=None, maxiter=240, tol=1e-5, callback=None, seed_eV=0.0):
        if p is None or ts is None:
            p, ts = self.initial(seed_eV)
        hist, last, offset = [], {}, [None]

        class Converged(Exception):
            pass

        def fun(x):
            val, grad, state = self.objective(x)
            if offset[0] is None:
                offset[0] = val
            last.clear()
            last.update(state)
            rec = {k: v for k, v in state.items() if not isinstance(v, (np.ndarray, list))}
            rec["iteration"] = len(hist) + 1
            hist.append(rec)
            if callback:
                callback(rec)
            if state["full_residual_eV"] < tol:
                raise Converged()
            return val - offset[0], grad

        scale = max([1.] + list(self.u) + [float(g["v"].max()) for g in self.groups])
        try:
            opt = minimize(fun, self.pack(p, ts), jac=True, method="L-BFGS-B",
                           options=dict(maxiter=int(maxiter), maxfun=int(maxiter) * 2, gtol=tol / (8 * scale),
                                        ftol=0., maxls=35, maxcor=30))
            fun(opt.x)
            message = str(opt.message)
        except Converged:
            message = "Full potential residual reached tolerance"
        return dict(last, converged=bool(last["full_residual_eV"] < tol), iterations=len(hist), history=hist,
                    message=message, tolerance_eV=float(tol))


# ---------------------------------------------------------------- structure → sites and bonds
def parse_pairs(V) -> List[dict]:
    """[{"pair": "Mn-O" or ("Mn", "O"), "V": eV, "cutoff": Å}] (or {"Mn-O": (V, cutoff)}) → normalised list."""
    if isinstance(V, dict):
        V = [dict(pair=k, V=(v[0] if isinstance(v, (list, tuple)) else v),
                  cutoff=(v[1] if isinstance(v, (list, tuple)) and len(v) > 1 else 3.0)) for k, v in V.items()]
    out = []
    for e in V or []:
        pr = e.get("pair") if isinstance(e, dict) else None
        if pr is None:
            pr = (e.get("a"), e.get("b"))
        a, b = (pr.replace("–", "-").split("-") if isinstance(pr, str) else pr)
        a, b = str(a).strip(), str(b).strip()
        v = e.get("V", e.get("v"))
        if v in (None, "") or float(v) <= 0 or not a or not b:
            continue
        out.append(dict(a=a, b=b, V=float(v), cutoff=float(e.get("cutoff", e.get("cutoff_A", 3.0)))))
    return out


def manifold(entry) -> List[int]:
    """Hubbard-manifold slots of one atom: the complete d shell, else the p shell, else s."""
    for shell in (D_SLOTS, P_SLOTS, S_SLOTS):
        if all(s in entry["slots"] for s in shell):
            return shell
    raise ValueError(f"No complete s, p or d shell for {entry['element']}")


def _frac_and_cell(structure, hr):
    if hasattr(structure, "lattice"):                                       # pymatgen
        return np.asarray(structure.frac_coords, float), np.asarray(structure.lattice.matrix, float), \
            [s.specie.symbol for s in structure]
    cell = np.asarray(structure.get_cell(), float)                          # ASE
    return np.asarray(structure.get_scaled_positions(wrap=False), float), cell, structure.get_chemical_symbols()


def find_bonds(frac, cell, symbols, a, b, cutoff, periodic=(True, True, True)):
    """Undirected a-b bonds (i, j, R, d) shorter than ``cutoff`` Å, counted once (i is an ``a`` atom, j a ``b`` atom
    in cell R; for a == b only one of (i, j, R) / (j, i, -R) is kept). Positions are wrapped into [0, 1) first, the
    convention of the Tailwater Hamiltonian."""
    frac = np.mod(np.asarray(frac, float), 1.0)
    cart = frac @ cell
    inv = np.linalg.inv(cell)
    nmax = [int(np.ceil(cutoff * np.linalg.norm(inv[:, x]))) + 1 if periodic[x] else 0 for x in range(3)]
    imgs = np.array([(i, j, k) for i in range(-nmax[0], nmax[0] + 1) for j in range(-nmax[1], nmax[1] + 1)
                     for k in range(-nmax[2], nmax[2] + 1)])
    ia = [i for i, s in enumerate(symbols) if s == a]
    ib = [j for j, s in enumerate(symbols) if s == b]
    out = []
    for i in ia:
        for j in ib:
            d = np.linalg.norm(cart[j] + imgs @ cell - cart[i], axis=1)
            for R, dist in zip(imgs[(d < cutoff) & (d > 1e-6)], d[(d < cutoff) & (d > 1e-6)]):
                R = tuple(int(x) for x in R)
                if a == b and (j < i or (j == i and R <= tuple(-x for x in R))):
                    continue
                out.append((i, j, R, float(dist)))
    return sorted(out)


def add_uv_correction(hr, onsite, bonds):
    """New SparseHR = hr + on-site matrix ``onsite`` (n, n) + inter-site hoppings ``bonds`` = [(rows, cols, R, T)]."""
    from ._hubbard_core import add_onsite_potential
    from .sparse import SparseHR
    h = add_onsite_potential(hr, onsite)
    rows, cols, Rs, vals = [h.rows], [h.cols], [h.Rs], [h.vals]
    for bi, bj, R, T in bonds:
        T = np.asarray(T, complex)
        keep = np.abs(T) > 0
        a, c = np.nonzero(keep)
        rows.append(np.asarray(bi)[a])
        cols.append(np.asarray(bj)[c])
        Rs.append(np.tile(np.asarray(R, int), (len(a), 1)))
        vals.append(T[keep])
    return SparseHR(hr.num_wann, h.on_site, np.concatenate(rows), np.concatenate(cols), np.vstack(Rs),
                    np.concatenate(vals), cell=hr.cell, positions=hr.positions)


# ---------------------------------------------------------------- driver
@dataclass
class HubbardUVResult:
    converged: bool
    hr: Optional[object]
    summary_dict: dict
    state: dict = field(default_factory=dict)

    def summary(self) -> str:
        s = self.summary_dict
        lines = [f"{'converged' if s['converged'] else 'NOT converged'} after {s['iterations']} iterations "
                 f"(residual {s['residual_eV']:.2e} eV); U {s['u_eff_eV']}; V "
                 + ", ".join(f"{p['pair']} {p['V_eV']} eV ({p['bonds']} bonds < {p['cutoff_A']} Å)"
                             for p in s["v_pairs"]),
                 f"gap {s['baseline']['gap_eV']} -> {s['corrected']['gap_eV']} eV on the {s['mesh']}-mesh"]
        for site in s["sites"]:
            lines.append(f"  {site['label']}: d population {site['d_population']:.3f}, moment {site['moment_muB']}")
        return "\n".join(lines)

    def as_dict(self):
        return self.summary_dict

    def save(self, path, **kw):
        from .results import save_result
        return save_result(path, "hubbard", json.loads(json.dumps(self.summary_dict, default=float)), **kw)


def build_solver(hr, structure, U=None, V=None, n_electrons=None, mesh=4, kT=0.025, tr=True, vacuum_axes=(),
                 folder=None, basis=None):
    """(solver, meta): the UVSolver for this Hamiltonian/structure with sites and bonds found from U and V."""
    from .conventions import kmesh
    hr = as_hr(hr)
    basis = basis or basis_of(hr, structure, folder)
    u = {k: float(v) for k, v in (U or {}).items() if v not in (None, "") and float(v) > 0}
    pairs = parse_pairs(V)
    offs = np.cumsum([0] + [len(b["slots"]) for b in basis])
    idx = lambda a, slots: [int(offs[a] + basis[a]["slots"].index(s)) for s in slots]
    sites, di, us = [], [], []
    for a, b in enumerate(basis):
        if b["element"] in u:
            if not all(s in b["slots"] for s in D_SLOTS):
                raise ValueError(f"No full d shell in the basis for {b['element']}")
            di.append(idx(a, D_SLOTS))
            us.append(u[b["element"]])
            sites.append(f"{a}:{b['element']}")
    groups, pinfo, bond_rows = {}, [], []
    if pairs:
        if structure is None:
            raise ValueError("V needs the structure (atom positions) to find the bonds.")
        frac, cell, syms = _frac_and_cell(structure, hr)
        if len(syms) != len(basis) or [b["element"] for b in basis] != list(syms):
            raise ValueError("The structure's atoms do not match the Hamiltonian's basis order.")
        per = tuple(x not in set(int(v) for v in vacuum_axes) for x in range(3))
        for pr in pairs:
            for e in (pr["a"], pr["b"]):
                if e not in syms:
                    raise ValueError(f"No {e} atom in the structure (V pair {pr['a']}-{pr['b']}).")
            bl = find_bonds(frac, cell, syms, pr["a"], pr["b"], pr["cutoff"], per)
            pinfo.append(dict(pair=f"{pr['a']}-{pr['b']}", V_eV=pr["V"], cutoff_A=pr["cutoff"], bonds=len(bl),
                              shortest_A=round(min([x[3] for x in bl]), 4) if bl else None,
                              longest_A=round(max([x[3] for x in bl]), 4) if bl else None))
            for i, j, R, d in bl:
                bi, bj = idx(i, manifold(basis[i])), idx(j, manifold(basis[j]))
                g = groups.setdefault((len(bi), len(bj)), dict(i=[], j=[], R=[], v=[]))
                g["i"].append(bi), g["j"].append(bj), g["R"].append(R), g["v"].append(pr["V"])
                bond_rows.append(dict(pair=f"{pr['a']}-{pr['b']}", i=i, j=j, R=list(R), distance_A=round(d, 4),
                                      V_eV=pr["V"], group=(len(bi), len(bj)), index=len(g["i"]) - 1))
        if not bond_rows:
            raise ValueError("No bonds within the cutoffs: increase the cutoff (Å) of the V pairs.")
    ne = int(n_electrons) if n_electrons else default_electrons(hr, mesh=4, vacuum_axes=vacuum_axes)
    ks = kmesh(mesh, vacuum_axes)
    h0 = np.array([hr.Hk(k).toarray() for k in ks])
    keys = sorted(groups)
    solver = UVSolver(h0, ks, di, us, [groups[k] for k in keys], ne, kT=kT, tr=tr)
    gpos = {k: n for n, k in enumerate(keys)}
    for r in bond_rows:
        r["group"] = gpos[r.pop("group")]
    return solver, dict(hr=hr, basis=basis, u=u, pairs=pinfo, sites=sites, bonds=bond_rows, ne=ne, kpoints=ks,
                        group_keys=keys)


def run(hr, structure=None, U: Optional[Dict[str, float]] = None, V=None, n_electrons: Optional[int] = None,
        mesh: int = 4, kT: float = 0.025, seed: str = "none", seed_eV: float = 0.2, maxiter: int = 500,
        tol: float = 1e-5, vacuum_axes=(), initial=None, folder=None, basis=None, log=None) -> HubbardUVResult:
    """Self-consistent static U (d shells of the elements in ``U``, eV) + V (element pairs, eV, within a cutoff Å).

    seed : "none" keeps time-reversal symmetry (non-magnetic); "ferro" drops it and starts from a ``seed_eV``
        exchange kick on the U sites. ``initial`` = (p, t) restarts from a previous run's ``state``."""
    from .sparse import SparseHR  # noqa: F401  (import check)
    from ._hubbard_core import spin_moments
    log = log or (lambda *_: None)
    ferro = seed == "ferro"
    solver, meta = build_solver(hr, structure, U, V, n_electrons, mesh, kT, tr=not ferro, vacuum_axes=vacuum_axes,
                                folder=folder, basis=basis)
    hr = meta["hr"]
    log(f"Static U+V: {len(meta['sites'])} U site(s), {len(meta['bonds'])} V bond(s); {len(meta['kpoints'])} k-points, "
        f"{meta['ne']} electrons, kT {kT} eV" + ("" if not ferro else ", ferromagnetic seed"))
    for pr in meta["pairs"]:
        log(f"  V {pr['pair']} {pr['V_eV']} eV: {pr['bonds']} bonds < {pr['cutoff_A']} Å "
            f"({pr['shortest_A']}–{pr['longest_A']} Å)")
    p0 = [np.zeros((len(solver.di), solver.di.shape[1], solver.di.shape[1]), complex),
          [np.zeros(g["shape"], complex) for g in solver.groups]]
    base_rd, _, base_e, _ = solver.density(*p0)

    def cb(rec):
        if rec["iteration"] == 1 or rec["iteration"] % 10 == 0:
            log(f"iteration {rec['iteration']}  residual {rec['full_residual_eV']:.3g} eV  gap {rec['gap_eV']:.4f} eV")
    p, t = (initial if initial is not None else (None, None))
    r = solver.solve(p, t, maxiter=maxiter, tol=tol, callback=cb, seed_eV=seed_eV if ferro else 0.0)
    ne = meta["ne"]

    def edges(e):
        e = np.asarray(e)
        sep = float(e[:, ne].min() - e[:, ne - 1].max()) if ne < e.shape[1] else float("nan")
        return dict(gap_eV=round(max(0.0, sep), 4), signed_separation_eV=round(sep, 4))
    mom = spin_moments(list(r["rd"])) if len(r["rd"]) else []
    for b in meta["bonds"]:
        b["occupation_norm"] = round(float(np.linalg.norm(r["rb"][b["group"]][b["index"]])), 5)
    summary = dict(converged=r["converged"], u_eff_eV=meta["u"], v_pairs=meta["pairs"], nelectrons=ne, mesh=int(mesh),
                   kT_eV=float(kT), time_reversal_even=not ferro, iterations=r["iterations"],
                   residual_eV=float(r["full_residual_eV"]), message=r["message"],
                   baseline=edges(base_e), corrected=edges(r["eigenvalues"]),
                   energies=dict(model_free_energy_eV=r["model_free_energy_eV"], onsite_eV=r["onsite_energy_eV"],
                                 intersite_eV=r["intersite_energy_eV"]),
                   sites=[dict(label=lab, d_population=round(float(np.trace(x).real), 4),
                               moment_muB=[round(float(m), 3) for m in mm])
                          for lab, x, mm in zip(meta["sites"], r["rd"], mom)],
                   bonds=meta["bonds"],
                   note="Fixed-H0 static U+V (extended Dudarev, Timrov et al. 2023) on the Hubbard manifolds; "
                        "not charge self-consistent.")
    corrected = None
    if r["converged"]:
        onsite = np.zeros((hr.num_wann, hr.num_wann), complex)
        for ids, pp in zip(solver.di, r["p"]):
            onsite[np.ix_(ids, ids)] = pp
        onsite = .5 * (onsite + onsite.conj().T)
        hops = [(g["i"][n], g["j"][n], g["R"][n], t[n]) for g, t in zip(solver.groups, r["t"]) for n in range(len(t))]
        corrected = add_uv_correction(hr, onsite, hops)
        corrected.basis = getattr(hr, "basis", None) or meta["basis"]
        corrected.meta = dict(getattr(hr, "meta", None) or {}, hubbard=dict(u_eff_eV=meta["u"], v_pairs=meta["pairs"],
                                                                            mesh=int(mesh)))
    state = dict(p=r["p"], t=r["t"], rd=r["rd"], rb=r["rb"], eigenvalues=r["eigenvalues"], baseline_eigenvalues=base_e,
                 kpoints=meta["kpoints"])
    return HubbardUVResult(r["converged"], corrected, summary, state)
