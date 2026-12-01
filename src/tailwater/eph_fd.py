"""Electron-phonon coupling from finite-difference Tailwater Hamiltonians and MACE phonons.

Port of the CORP3 study pipeline (GM/corp3_eph_20261115, developer guide of 2026-11-16) with one change: the
displacement derivative dH/du is a CENTRAL FINITE DIFFERENCE of Hamiltonians predicted for displaced supercells
(any backend: the cloud API or the local model), instead of forward-mode autograd through the network. Everything
downstream follows the guide:

  vertex   D[3s+a, L, R, i, j] = dH(i in cell L, j in cell L+R) / du(atom s at cell 0, direction a)   [eV/A]
  G_a(R,q) = sum_L exp(-2 pi i q.L_ws) D[a,L,R]   with atom-aware Wigner-Seitz images (ws_maps)
  Gamma    = C(k+q)^dagger G_a(k,q) C(k);  M_ab(q) = sum_k,m,n Gamma_a Gamma_b* d(e_n,k) d(e_m,k+q) / (Nk N_F)
  A(qv)    = C_hbar/w(qv) f_a M_ab f_b*,  f = exp(+2 pi i q.tau) e/sqrt(m)       [eV]
  lambda   = 2 sum_qv W_q A/w;  lambda_tr from (|v_f|^2+|v_i|^2)/2 - v_f.v_i weights;  rho(T) from A_tr and w_p
  Tc       Allen-Dynes from lambda, omega_log, omega_2 and an explicit mu* (an estimate, not Eliashberg)

Conventions: energies eV, lengths A, masses amu, explicit spinor basis (no spin factor), phonon energies in eV.
NumPy/SciPy only (no torch): the Hamiltonians arrive as arrays, so this runs in any build.

Finite differences versus the API's sparsity cutoff: the hosted API drops hoppings below |H| = 0.01 eV. A matrix
element that crosses the cutoff between +h and -h would give a spurious (0.01 eV)/(2h) derivative, so the
difference is taken only where the element exists at BOTH displacements; elements present at one side only are
dropped and counted in the gates (their true derivative is ~|H| x decay ~ 0.02 eV/A, against ~1 eV/A for the
coupling-carrying hoppings). With an uncut Hamiltonian (local backend) nothing is dropped.
"""
from __future__ import annotations

import json
from pathlib import Path
import math
import time
from itertools import product

import numpy as np

C_HBAR = 0.00209007964            # eV A^2: hbar^2 / (2 amu) -> A(qv) prefactor (guide p. 5)
KB = 1.380649e-23
E_CHARGE = 1.602176634e-19
HBAR = 1.0545718176461565e-34
EPS0 = 8.8541878188e-12
KB_EV = KB / E_CHARGE
CUTOFF = 1e-5                     # eV: modes at or below are excluded from 1/w factors
SIGMAS = np.array([0.1, 0.075, 0.05])
WINDOW = 0.55                     # eV: k pairs need a retained band within this of mu at both ends
BAND_KEEP = 0.9                   # eV: bands crossing mu +- this are retained
SHIFT_FRAC = np.array([0.37, 0.41, 0.43])   # supercell translation in units of 1/N (keeps atoms off the cell faces)


# ------------------------------------------------------------------ defaults (guide's registered sizes)
def default_settings(nat, abc):
    """Registered-size rules from the guide: 1-atom cells 72^3 k / N=4 derivative supercell; 2-3 atoms 48^3 / 3;
    larger cells 32^3 or 24^3 / 3. q = 8^3. Phonon supercell ~20 A per axis (Al 7, HfB2 7, CaC6 5)."""
    nk = 72 if nat == 1 else 48 if nat <= 3 else 32 if nat <= 7 else 24
    n_el = 4 if nat == 1 else 3
    n_ph = [max(3, int(math.ceil(20.0 / x))) for x in abc]
    return dict(nk=nk, nq=8, n_el=n_el, phonon_supercell=n_ph, fd_step=0.005)


# ------------------------------------------------------------------ sparse-H helpers
def full_terms(h):
    """(rows, cols, R, vals) with Hermitian partners and on-site diagonal restored (tailwater SparseHR layout)."""
    n = int(h["num_wann"])
    return (np.r_[h["rows"], h["cols"], np.arange(n)], np.r_[h["cols"], h["rows"], np.arange(n)],
            np.concatenate([h["Rs"], -h["Rs"], np.zeros((n, 3), int)]).astype(int),
            np.r_[h["vals"], np.conj(h["vals"]), h["on_site"]].astype(complex))


def blocks(h):
    r, c, R, v = full_terms(h)
    uniq, inv = np.unique(R, axis=0, return_inverse=True)
    H = np.zeros((len(uniq), int(h["num_wann"]), int(h["num_wann"])), complex)
    np.add.at(H, (inv.ravel(), r, c), v)
    return uniq, H


def hk_eigs(R, H, ks, cell=None, keep=None, batch=1024, workers=1):
    """Eigenvalues for all bands; eigenvectors and band velocities (eV A) for `keep` bands when cell is given.
    `workers` > 1 diagonalises k batches concurrently (numpy releases the GIL in eigh / einsum; run with one BLAS
    thread per worker, as the e-ph worker does), each batch writing its own slice of the outputs."""
    nk, nw = len(ks), H.shape[-1]
    E = np.empty((nk, nw))
    C = V = None
    RC = None
    if cell is not None:
        nb = len(keep)
        C = np.empty((nk, nw, nb), complex)
        V = np.empty((nk, nb, 3))
        RC = 1j * (R @ cell)
    workers = max(1, int(workers or 1))
    if workers > 1:                                   # smaller batches so every worker gets several
        batch = int(max(16, min(batch, -(-nk // (4 * workers)))))

    def one(a):
        ph = np.exp(2j * np.pi * (ks[a:a + batch] @ R.T))
        hk = np.einsum("kr,rij->kij", ph, H, optimize=True)
        herm = float(abs(hk - hk.conj().transpose(0, 2, 1)).max())
        e, u = np.linalg.eigh((hk + hk.conj().transpose(0, 2, 1)) / 2)
        E[a:a + batch] = e
        if cell is not None:
            u = u[:, :, keep]
            dh = np.einsum("kr,ra,rij->kaij", ph, RC, H, optimize=True)
            V[a:a + batch] = np.einsum("kib,kaij,kjb->kba", u.conj(), dh, u, optimize=True).real
            C[a:a + batch] = u
        return herm

    starts = range(0, nk, batch)
    if workers == 1 or len(starts) == 1:
        maxherm = max([one(a) for a in starts] or [0.0])
    else:
        import concurrent.futures as cf
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            maxherm = max(pool.map(one, starts))
    return E, C, V, maxherm


def default_workers():
    """CPU cores to use by default: all but one."""
    import os
    return max(1, (os.cpu_count() or 2) - 1)


def mu_count(e, ne, kT=0.025):
    """Chemical potential holding ne electrons per cell (Fermi-Dirac kT, explicit spinor states)."""
    from scipy.special import expit
    lo, hi = float(e.min()), float(e.max())
    nk = e.shape[0]
    for _ in range(64):
        mu = 0.5 * (lo + hi)
        if expit((mu - e) / kT).sum() / nk < ne:
            lo = mu
        else:
            hi = mu
    return 0.5 * (lo + hi)


def gaussian(x, s):
    return np.exp(-0.5 * (x / s) ** 2) / (s * np.sqrt(2 * np.pi))


# ------------------------------------------------------------------ supercell plan
def supercell_plan(prim_lattice, prim_frac, species, N, h):
    """Structures to evaluate: base N^3 supercell and +-h Cartesian displacements of every primitive atom (cell 0).

    Returns dict with lattice, species list, frac coords per job, and the mapping arrays (species index per
    supercell atom, unwrapped cell vector L_eff). All atoms are translated by SHIFT_FRAC/N and wrapped into [0,1),
    and L_eff is computed from the wrapped positions, so the API's own wrapping is a no-op."""
    A = np.asarray(prim_lattice, float)
    tau = np.asarray(prim_frac, float) % 1.0
    nat = len(tau)
    cells = np.array(list(product(range(N), repeat=3)), int)
    basis = np.repeat(np.arange(nat)[None], len(cells), 0).ravel()          # supercell atom -> primitive index
    Lc = np.repeat(cells, nat, 0)
    f = ((Lc + tau[basis]) / N + SHIFT_FRAC / N)
    fw = f % 1.0
    L_eff = np.rint(fw * N - tau[basis] - SHIFT_FRAC).astype(int)
    assert np.allclose((L_eff + tau[basis] + SHIFT_FRAC) / N, fw, atol=1e-9)
    Asc = N * A
    jobs = [dict(label="base", frac=fw)]
    for s in range(nat):
        i0 = int(np.where((basis == s) & np.all(Lc == 0, axis=1))[0][0])
        for a in range(3):
            for sgn, tag in ((1, "p"), (-1, "m")):
                cart = fw @ Asc
                cart[i0, a] += sgn * h
                jobs.append(dict(label=f"d{s}_{a}_{tag}", frac=(cart @ np.linalg.inv(Asc)), atom=i0, axis=a, sign=sgn,
                                 basis_atom=s))
    return dict(N=N, h=h, lattice=Asc, species=[species[b] for b in basis], basis=basis, L_eff=L_eff, tau=tau,
                prim_lattice=A, jobs=jobs)


def _orbital_atoms(h, plan, frac_sent):
    """Map orbitals to supercell atoms by position (fractional, modulo 1) and check the returned order."""
    cell = np.asarray(h["cell"], float)
    pos = np.asarray(h["positions"], float)
    fo = pos @ np.linalg.inv(cell)
    d = fo[:, None, :] - frac_sent[None, :, :]
    d -= np.rint(d)
    dist = np.linalg.norm(d @ cell, axis=2)
    site = dist.argmin(1)
    if dist[np.arange(len(site)), site].max() > 0.05:
        raise RuntimeError("Hamiltonian orbital positions do not match the submitted supercell (atom order or cell "
                           "changed by the backend).")
    if np.any(np.diff(site) < 0):
        raise RuntimeError("The backend reordered atoms; the orbital-to-atom map is not monotonic.")
    return site


# ------------------------------------------------------------------ vertex assembly (finite differences)
def assemble_vertex(plan, hrs, prim_h, log=print):
    """Central-difference vertex D and the folded base Hamiltonian, with the guide's mapping checks.

    hrs: dict label -> sparse-H dict (num_wann, on_site, rows, cols, Rs, vals, cell, positions) for every job.
    prim_h: the primitive sparse H from the SAME backend and threshold."""
    N, h, nat = plan["N"], plan["h"], len(plan["tau"])
    L_eff, basis = plan["L_eff"], plan["basis"]
    base = hrs["base"]
    site = _orbital_atoms(base, plan, plan["jobs"][0]["frac"])
    counts_sc = np.bincount(site, minlength=len(basis))
    prim_counts = np.array([counts_sc[np.where(basis == s)[0][0]] for s in range(nat)])
    for s in range(nat):
        if not np.all(counts_sc[basis == s] == prim_counts[s]):
            raise RuntimeError("Orbital count differs between equivalent supercell atoms.")
    off = np.r_[0, np.cumsum(prim_counts)]
    nw = int(off[-1])
    if int(prim_h["num_wann"]) != nw:
        raise RuntimeError(f"Primitive H has {int(prim_h['num_wann'])} orbitals, the supercell implies {nw} per cell.")
    first = np.r_[0, np.cumsum(counts_sc)][:-1]
    orblocal = np.concatenate([np.arange(c) + off[basis[a]] for a, c in enumerate(counts_sc)])
    Lw = L_eff % N

    def mapped(hd):
        r, c, R, v = full_terms(hd)
        rt = N * R + L_eff[site[c]] - L_eff[site[r]]
        li = np.ravel_multi_index(Lw[site[r]].T, (N,) * 3)
        return r, c, R, v, rt, li

    r0, c0, R0, v0, rt0, li0 = mapped(base)
    herm = _hermiticity(base)
    Rs = np.unique(rt0, axis=0)
    Rkey = {tuple(x): i for i, x in enumerate(Rs)}

    def rindex(rt):
        out = np.empty(len(rt), int)
        for n, x in enumerate(map(tuple, rt)):
            j = Rkey.get(x)
            if j is None:                 # a displaced cell may carry a hop the base did not (cutoff)
                j = Rkey[x] = len(Rkey)
            out[n] = j
        return out

    ir0 = rindex(rt0)
    sel = li0 == 0
    blocks_D = {}
    stats = dict(kept=0, dropped_one_side=0, dropped_abs_max=0.0)
    nsc = int(base["num_wann"])
    for s in range(nat):
        for a in range(3):
            hp, hm = hrs[f"d{s}_{a}_p"], hrs[f"d{s}_{a}_m"]
            rp, cp, Rp, vp = full_terms(hp)
            rm, cm, Rm, vm = full_terms(hm)
            kp = _encode(rp, cp, Rp, nsc)
            km = _encode(rm, cm, Rm, nsc)
            common, ip, im = np.intersect1d(kp, km, assume_unique=False, return_indices=True)
            only = np.setxor1d(kp, km)
            stats["kept"] += len(common)
            stats["dropped_one_side"] += len(only)
            if len(only):
                vals_only = np.r_[np.abs(vp[np.isin(kp, only)]), np.abs(vm[np.isin(km, only)])]
                stats["dropped_abs_max"] = max(stats["dropped_abs_max"], float(vals_only.max()))
            r, c, R = rp[ip], cp[ip], Rp[ip]
            dv = (vp[ip] - vm[im]) / (2 * h)
            rt = N * R + L_eff[site[c]] - L_eff[site[r]]
            li = np.ravel_multi_index(Lw[site[r]].T, (N,) * 3)
            blocks_D[3 * s + a] = (li, rindex(rt), orblocal[r], orblocal[c], dv)
            log(f"  derivative atom {s} axis {'xyz'[a]}: {len(common)} elements, {len(only)} one-sided (dropped)")

    nR = len(Rkey)
    Rs = np.array(sorted(Rkey, key=Rkey.get), int)
    Hp = np.zeros((nR, nw, nw), complex)
    np.add.at(Hp, (ir0[sel], orblocal[r0][sel], orblocal[c0][sel]), v0[sel])
    D = np.zeros((3 * nat, N ** 3, nR, nw, nw), np.complex64)     # complex64 as in the study's vertex_full.npz
    for ai, (li, ir, ri, ci, dv) in blocks_D.items():
        np.add.at(D[ai], (li, ir, ri, ci), dv.astype(np.complex64))
    # mapping check: folded base supercell spectrum == primitive spectrum
    Rp_, H0 = blocks(prim_h)
    ks = np.array([[0, 0, 0], [0.17, 0.23, 0.31], [0.5, 0, 0.5]])
    Ep = hk_eigs(Rp_, H0, ks)[0]
    Es = hk_eigs(Rs, Hp, ks)[0]
    map_err = float(abs(Ep - Es).max())
    asum = np.zeros((3, nR, nw, nw), complex)
    for s in range(nat):
        for a in range(3):
            asum[a] += D[3 * s + a].sum(0)
    asr = float(np.linalg.norm(asum) / max(np.linalg.norm(D), 1e-30))
    v = dict(D=D, Rs=Rs, L=np.array(list(product(range(N), repeat=3)), int), Hp=Hp, primitive_R=Rp_, primitive_H=H0,
             source_N=N, tau=plan["tau"], primitive_orbital_counts=prim_counts)
    gates = [
        dict(name="hermiticity", passed=herm < 2e-5, value=herm, detail=f"base supercell max |H - H^dagger| {herm:.2e} eV"),
        dict(name="folding", passed=map_err < 1e-3, value=map_err,
             detail=f"folded supercell vs primitive spectrum, 3 k points: {map_err:.2e} eV (must be < 1e-3)"),
        dict(name="acoustic_sum", passed=True, value=asr,
             detail=f"relative acoustic derivative-sum residual {asr:.3f} (diagnostic)"),
        dict(name="fd_mask", passed=True, kept=stats["kept"], dropped=stats["dropped_one_side"], value=stats["dropped_abs_max"],
             detail=f"{stats['kept']} matrix elements differenced; {stats['dropped_one_side']} present at one "
                    f"displacement only were dropped (largest |H| dropped {stats['dropped_abs_max']:.3g} eV)"),
    ]
    if map_err >= 1e-3:
        raise RuntimeError(f"Supercell/primitive folding check failed ({map_err:.2e} eV >= 1e-3 eV): the supercell "
                           "Hamiltonian does not reproduce the primitive one (orbital order or periodic indexing).")
    return v, gates


def _encode(r, c, R, n):
    Rr = R + 64
    if Rr.min() < 0 or Rr.max() >= 128:
        raise RuntimeError("Lattice vector out of range for key encoding.")
    return ((r.astype(np.int64) * n + c) * 128 + Rr[:, 0]) * 16384 + Rr[:, 1] * 128 + Rr[:, 2]


def _hermiticity(h):
    """max |H_ij(R) - conj(H_ji(-R))| over stored pairs; SparseHR stores one direction, so this checks the on-site
    blocks (where both directions are stored) and duplicate bonds."""
    r, c, R, v = full_terms(h)
    k = _encode(r, c, R, int(h["num_wann"]))
    kt = _encode(c, r, -R, int(h["num_wann"]))
    order = np.argsort(k)
    pos = np.searchsorted(k[order], kt)
    pos = np.clip(pos, 0, len(k) - 1)
    hit = k[order][pos] == kt
    if not hit.any():
        return 0.0
    return float(abs(v[hit] - np.conj(v[order][pos][hit])).max())


# ------------------------------------------------------------------ Wigner-Seitz vertex Fourier transform
def ws_maps(v, cell):
    N = int(v["source_N"])
    L, R, tau = v["L"], v["Rs"], v["tau"]
    maps = {}
    shifts = np.array(list(product(range(-2, 3), repeat=3))) * N
    for s, i, j in product(range(len(tau)), repeat=3):
        center = L[:, None, :] + R[None, :, :] / 2 + (tau[i] + tau[j]) / 2 - tau[s]
        d2 = np.sum(((center[:, :, None, :] - shifts[None, None, :, :]) @ cell) ** 2, axis=-1)
        good = np.isclose(d2, d2.min(axis=-1, keepdims=True), atol=1e-8, rtol=0)
        il, ir, ish = np.nonzero(good)
        weight = 1 / good.sum(axis=-1)[il, ir]
        maps[s, i, j] = (il, ir, L[il] - shifts[ish], weight)
    return maps


def G_at_q(v, q, maps):
    D = v["D"]
    nr, nw = len(v["Rs"]), D.shape[-1]
    off = np.r_[0, np.cumsum(v["primitive_orbital_counts"])]
    G = np.zeros((3 * len(v["tau"]), nr, nw, nw), complex)
    for (s, i, j), (il, ir, Lu, weight) in maps.items():
        si, sj = slice(off[i], off[i + 1]), slice(off[j], off[j + 1])
        phase = np.zeros((len(v["L"]), nr), complex)
        np.add.at(phase, (il, ir), weight * np.exp(-2j * np.pi * (Lu @ q)))
        G[3 * s:3 * s + 3, :, si, sj] = np.einsum("lr,alrij->arij", phase, D[3 * s:3 * s + 3, :, :, si, sj],
                                                    optimize=True)
    return G


# ------------------------------------------------------------------ Fermi-surface integration
def integrate(v, cell, ne, nk, nq, workers=1, mu_mode="zero", log=print, progress=None, cancelled=None,
              k_budget_mib=1024):
    """Cartesian response M[channel, sigma, q, 3nat, 3nat] on a full (unreduced) q mesh; guide section 4."""
    if nk % nq:
        raise ValueError(f"The k mesh ({nk}) must be divisible by the q mesh ({nq}).")
    t0 = time.time()
    nat = len(v["tau"])
    na = 3 * nat
    R, H = v["primitive_R"], v["primitive_H"]
    nw = H.shape[-1]
    # preliminary 32^3 half-shifted scan: band window and mu
    ns = 32
    kscan = (np.indices((ns,) * 3).reshape(3, -1).T + 0.5) / ns
    Es = hk_eigs(R, H, kscan, workers=workers)[0]
    mu0 = mu_count(Es, ne) if mu_mode == "neutral" else 0.0
    keep = np.where((Es.max(0) > mu0 - BAND_KEEP) & (Es.min(0) < mu0 + BAND_KEEP))[0]
    if len(keep) == 0:
        raise ValueError("No band within 0.9 eV of the Fermi level: an insulator has no Fermi-surface coupling.")
    kshift = 0.5 if nat == 1 else 0.0
    ijk = np.indices((nk,) * 3).reshape(3, -1).T
    ks = (ijk + kshift) / nk
    nkt = len(ks)
    log(f"Electronic mesh {nk}^3 = {nkt} k points ({'half-shifted' if kshift else 'Gamma-centred'}), "
        f"{nw} orbitals, bands kept {keep.tolist()}")
    t_diag = time.time()
    Eall, C, V, herm = hk_eigs(R, H, ks, cell=cell, keep=keep, workers=workers)
    log(f"  diagonalised {nkt} k points on {max(1, int(workers))} core(s) in {time.time() - t_diag:.1f} s")
    mu = mu_count(Eall, ne) if mu_mode == "neutral" else 0.0
    crossing = np.where((Eall.min(0) < mu) & (Eall.max(0) > mu))[0]
    if len(crossing) == 0:
        raise ValueError("No Fermi-surface crossing on this mesh; a broadening-induced metallic lambda is not "
                         "reported (the system is an insulator at this filling).")
    deltaall = np.array([gaussian(Eall - mu, s) for s in SIGMAS])
    dos = deltaall.sum(axis=(1, 2)) / nkt
    excluded = np.setdiff1d(np.arange(nw), keep)
    omitted = deltaall[:, :, excluded].sum(axis=(1, 2)) / nkt / dos
    E = Eall[:, keep]
    delta = deltaall[:, :, keep]
    del Eall, deltaall
    v2 = (V * V).sum(axis=2)
    meanv2 = (delta * v2).sum(axis=(1, 2)) / nkt / dos
    vol = abs(np.linalg.det(cell))
    plasma = np.sqrt(4 * np.pi * 14.399645478 / vol * dos * meanv2 / 3)
    q = np.indices((nq,) * 3).reshape(3, -1).T / nq
    maps = ws_maps(v, cell)
    log(f"mu = {mu:+.4f} eV ({'neutral filling, ' + format(ne, 'g') + ' e/cell' if mu_mode == 'neutral' else 'model zero'}); "
        f"N_F = {dos[0]:.4f} states/eV/cell at sigma 0.1 eV; plasma {plasma[0]:.3f} eV; {nq ** 3} q points")
    phase_all = np.exp(2j * np.pi * (ks @ v["Rs"].T)) if nkt * len(v["Rs"]) * 16 < 1.5e9 else None
    nb = len(keep)
    bytes_per_k = 16 * (2 * na * nw * nw + 3 * na * nb * nb + na * na * nb * nb + 12 * nb * nb)
    k_batch = min(1024, max(1, int(k_budget_mib * 2 ** 20 / bytes_per_k)))
    M = np.zeros((3, len(SIGMAS), len(q), na, na), complex)
    shiftk = np.rint(q * nk).astype(int)

    def one_q(iq):
        Qm = np.zeros((3, len(SIGMAS), na, na), complex)
        ikq = np.ravel_multi_index(((ijk + shiftk[iq]) % nk).T, (nk,) * 3)
        idx = np.where((abs(E - mu).min(1) < WINDOW) & (abs(E[ikq] - mu).min(1) < WINDOW))[0]
        Gq = G_at_q(v, q[iq], maps).transpose(1, 0, 2, 3).reshape(len(v["Rs"]), -1)
        for a in range(0, len(idx), k_batch):
            if cancelled and cancelled():
                return None
            ki = idx[a:a + k_batch]
            kf = ikq[ki]
            ph = phase_all[ki] if phase_all is not None else np.exp(2j * np.pi * (ks[ki] @ v["Rs"].T))
            G = (ph @ Gq).reshape(len(ki), na, nw, nw)
            gc = (C[kf].conj().swapaxes(-1, -2)[:, None] @ G) @ C[ki][:, None]
            vi, vf = V[ki][:, None, :, :], V[kf][:, :, None, :]
            ov = ((vf * vf).sum(-1) + (vi * vi).sum(-1)) / 2
            iv = (vf * vi).sum(-1)
            pair = delta[:, kf, :, None] * delta[:, ki, None, :]
            wb = np.stack([pair, pair * ov[None] / meanv2[:, None, None, None],
                           pair * iv[None] / meanv2[:, None, None, None]])
            wb /= nkt * dos[None, :, None, None, None]
            xx = np.einsum("kamn,kbmn->abkmn", gc, gc.conj(), optimize=True).reshape(na * na, -1)
            ww = wb.reshape(3 * len(SIGMAS), -1)
            Qm += (xx @ ww.T).reshape(na, na, 3, len(SIGMAS)).transpose(2, 3, 0, 1)
        return Qm

    import concurrent.futures as cf
    done = 0
    with cf.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futs = {pool.submit(one_q, iq): iq for iq in range(len(q))}
        for fu in cf.as_completed(futs):
            res = fu.result()
            if res is None:
                raise RuntimeError("cancelled")
            M[:, :, futs[fu]] = res
            done += 1
            if progress:
                progress(done, len(q), time.time() - t0)
    gates = [
        dict(name="fermi_crossing", passed=True, value=len(crossing), detail=f"bands crossing mu: {crossing.tolist()}"),
        dict(name="band_window", passed=bool(omitted.max() < 1e-10), value=float(omitted.max()),
             detail=f"smeared DOS fraction in discarded bands {omitted.max():.1e} (must be < 1e-10)"),
        dict(name="hermiticity_k", passed=herm < 2e-5, value=herm, detail=f"max |H(k) - H(k)^dagger| {herm:.1e} eV"),
    ]
    if omitted.max() >= 1e-10:
        raise RuntimeError(f"Discarded bands carry {omitted.max():.1e} of the smeared DOS (limit 1e-10).")
    return dict(M=M, q=q, nk=nk, nq=nq, k_shift=kshift, mu_eV=mu, mu_scan_eV=mu0, dos=dos, plasma=plasma,
                meanv2=meanv2, keep=keep, crossing=crossing, omitted=omitted, seconds=time.time() - t0,
                k_batch=k_batch), gates


# ------------------------------------------------------------------ phonon projection and observables
def phonon_factors(ev, q, tau, masses):
    phase = np.repeat(np.exp(2j * np.pi * (q @ tau.T)), 3, axis=1)
    return ev * phase[:, :, None] / np.repeat(np.sqrt(masses), 3)[None, :, None]


def observables(resp, ph, T=None):
    nq = resp["nq"]
    w = ph[f"w{nq}_eV"]
    if (w < -CUTOFF).sum():
        raise ValueError(f"Unstable phonons on the q{nq} grid (lowest {w.min() * 1000:.2f} meV): lambda is undefined. "
                         "Use a larger phonon supercell or check the structure; imaginary modes are not removed.")
    masses = ph["masses_amu"] if "masses_amu" in ph else np.atleast_1d(ph["mass_amu"]).astype(float)  # older caches
    tau = ph["tau"] if "tau" in ph else np.zeros((len(masses), 3))
    f = phonon_factors(ph[f"ev{nq}"], ph[f"q{nq}"], tau, masses)
    valid = w > CUTOFF
    S = np.einsum("qav,tsqab,qbv->tsqv", f, resp["M"], f.conj(), optimize=True).real
    S *= C_HBAR / np.where(valid, w, 1)[None, None]
    S *= valid[None, None]
    A, Aout, Ain = S
    Atr = Aout - Ain
    W = np.ones(len(w)) / nq ** 3
    winv = np.where(valid, 1 / np.maximum(w, CUTOFF), 0)
    lam = 2 * np.einsum("sqv,qv,q->s", A, winv, W)
    lt = 2 * np.einsum("sqv,qv,q->s", Atr, winv, W)
    T = np.arange(0.0, 501.0, 10.0) if T is None else np.asarray(T, float)
    rho = np.array([rho_T(w, Atr[i], W, float(resp["plasma"][i]), T) for i in range(len(SIGMAS))])
    neg = float(min(A.min(), Atr.min()))
    return dict(w_eV=w, A_eV=A, Atr_eV=Atr, Aout_eV=Aout, Ain_eV=Ain, lambda_ep=lam, lambda_tr=lt, T_K=T,
                rho_uohm_cm=rho, W=W, min_spectral_weight=neg)


def rho_T(omega, Atr, weights, plasma_eV, T):
    """Scalar harmonic e-ph resistivity (micro-ohm cm), guide section 6 / postprocess_eph.rho."""
    t = np.asarray(T, float)
    valid = omega > CUTOFF
    om = omega[valid]
    mass = (Atr * weights[:, None])[valid]
    out = np.zeros_like(t)
    pos = t > 0
    x = om[None, :] / (2 * KB_EV * t[pos, None])
    kern = np.ones_like(x)
    use = x > 1e-6
    ratio = 2 * x[use] * np.exp(-x[use]) / (-np.expm1(-2 * x[use]))
    kern[use] = ratio ** 2
    integ = np.sum(kern * mass[None, :] / om[None, :], axis=1)
    omega_p = plasma_eV * E_CHARGE / HBAR
    out[pos] = 4 * np.pi * KB * t[pos] / (HBAR * EPS0 * omega_p ** 2) * integ * 1e8
    return out


def moments(omega, A, weights):
    valid = omega > CUTOFF
    om = omega[valid]
    mass = (A * weights[:, None])[valid]
    contrib = 2 * mass / om
    lam = float(contrib.sum())
    if lam <= 0:
        return lam, None, None
    log = float(np.exp(np.sum(contrib * np.log(om)) / lam))
    second = float(np.sqrt(np.sum(contrib * om ** 2) / lam))
    return lam, log, second


def allen_dynes(lam, olog, o2, mu_star):
    den = lam - mu_star * (1 + 0.62 * lam)
    if olog is None or den <= 0 or min(lam, olog, o2) <= 0:
        return dict(mu_star=float(mu_star), Tc_K=None, status="outside the Allen-Dynes positive-denominator regime")
    r = o2 / olog
    L1 = 2.46 * (1 + 3.8 * mu_star)
    L2 = 1.82 * (1 + 6.3 * mu_star) * r
    f1 = (1 + (lam / L1) ** 1.5) ** (1 / 3)
    f2 = 1 + (r - 1) * lam ** 2 / (lam ** 2 + L2 ** 2)
    tc = f1 * f2 * olog / KB_EV / 1.2 * np.exp(-1.04 * (1 + lam) / den)
    return dict(mu_star=float(mu_star), Tc_K=float(tc), f1=float(f1), f2=float(f2),
                status="isotropic Allen-Dynes estimate")


def spectra(obs, resp, mu_stars=(0.10, 0.13, 0.15), bin_meV=0.25):
    """alpha2F / alpha_tr2F histograms (area-exact), cumulative lambda, rho(T), moments and Tc per sigma."""
    omega, W = obs["w_eV"], obs["W"]
    valid = omega > CUTOFF
    edges = np.arange(0, float(omega.max()) + 2 * bin_meV / 1000, bin_meV / 1000)
    centers = (edges[:-1] + edges[1:]) / 2
    width = np.diff(edges)
    per = []
    for i, s in enumerate(SIGMAS):
        mass = (obs["A_eV"][i] * W[:, None])[valid]
        tmass = (obs["Atr_eV"][i] * W[:, None])[valid]
        h = np.histogram(omega[valid], bins=edges, weights=mass)[0] / width
        ht = np.histogram(omega[valid], bins=edges, weights=tmass)[0] / width
        area_err = float(abs(np.sum(h * width) - mass.sum()))
        cum = np.cumsum(np.histogram(omega[valid], bins=edges, weights=2 * mass / omega[valid])[0])
        lam, olog, o2 = moments(omega, obs["A_eV"][i], W)
        lt = moments(omega, obs["Atr_eV"][i], W)[0]
        T = obs["T_K"]
        per.append(dict(sigma_eV=float(s), lambda_ep=lam, lambda_tr=lt,
                        omega_log_meV=None if olog is None else 1000 * olog,
                        omega2_meV=None if o2 is None else 1000 * o2,
                        plasma_eV=float(resp["plasma"][i]), dos_states_eV_cell=float(resp["dos"][i]),
                        rho_300K_uohm_cm=float(rho_T(omega, obs["Atr_eV"][i], W, float(resp["plasma"][i]), [300])[0]),
                        Tc_estimates=[allen_dynes(lam, olog, o2, m) for m in mu_stars],
                        alpha2F=np.round(h, 7).tolist(), alpha2F_tr=np.round(ht, 7).tolist(),
                        cum_lambda=np.round(cum, 6).tolist(), rho=np.round(obs["rho_uohm_cm"][i], 5).tolist(),
                        histogram_area_error=area_err))
    return dict(energy_meV=np.round(centers * 1000, 4).tolist(), bin_meV=bin_meV, T_K=obs["T_K"].tolist(),
                per_sigma=per, mu_stars=list(map(float, mu_stars)))


T_DEFAULT = (0.0, 500.0, 10.0)


def t_grid(t_min=0.0, t_max=500.0, t_step=10.0):
    """Temperature grid for rho(T): t_min..t_max inclusive in steps of t_step (K)."""
    t_min, t_max, t_step = float(t_min), float(t_max), float(t_step)
    if not (0 <= t_min < t_max <= 5000) or t_step <= 0 or (t_max - t_min) / t_step > 5000:
        raise ValueError("Temperature range must satisfy 0 <= T_min < T_max <= 5000 K with at most 5000 steps.")
    n = int(np.floor((t_max - t_min) / t_step + 1e-9))
    T = t_min + t_step * np.arange(n + 1)
    return np.unique(np.r_[T, t_max]) if T[-1] < t_max - 1e-9 else T


def write_rho_tsv(out, T, rho_per_sigma, rho0=0.0):
    """rho_sigma*.tsv: electron-phonon rho and (Matthiessen) rho0 + rho_e-ph, one file per sigma."""
    for s, r in zip(SIGMAS, rho_per_sigma):
        r = np.asarray(r, float)
        np.savetxt(Path(out) / f"rho_sigma{s:.3f}.tsv", np.c_[T, r, r + rho0], delimiter="\t",
                   header=f"T_K\trho_ep_uohm_cm\trho_total_uohm_cm (rho0 = {rho0:g} uOhm cm, Matthiessen)")


def recompute_rho(out, summary, t_min, t_max, t_step, rho0=0.0):
    """Re-evaluate rho(T) on a new grid from the saved modes of a finished run (no Hamiltonians, no phonons)."""
    out = Path(out)
    if rho0 < 0:
        raise ValueError("Residual resistivity must be >= 0.")
    try:
        ob = np.load(out / "observables_fd.npz", allow_pickle=False)
        rs = np.load(out / "response_fd.npz", allow_pickle=False)
    except FileNotFoundError:
        raise ValueError("The mode files of this run are gone; recompute the electron-phonon result.")
    w, Atr, W, plasma = ob["w_eV"], ob["Atr_eV"], ob["W"], rs["plasma_eV"]
    lt_files = [moments(w, Atr[i], W)[0] for i in range(len(SIGMAS))]
    lt_sum = [ps["lambda_tr"] for ps in summary["spectra"]["per_sigma"]]
    if not np.allclose(lt_files, lt_sum, rtol=1e-6, atol=1e-9):
        raise ValueError("The saved files belong to a newer electron-phonon run than this result; "
                         "open that run or recompute this one.")
    T = t_grid(t_min, t_max, t_step)
    rho = [rho_T(w, Atr[i], W, float(plasma[i]), T) for i in range(len(SIGMAS))]
    write_rho_tsv(out, T, rho, rho0)
    sp = summary["spectra"]
    sp["T_K"] = T.tolist()
    sp["rho0_uohm_cm"] = float(rho0)
    for ps, r in zip(sp["per_sigma"], rho):
        ps["rho"] = np.round(r, 5).tolist()
    summary["settings"].update(T_min=float(t_min), T_max=float(t_max), T_step=float(t_step), rho0_uohm_cm=float(rho0))
    (out / "summary.json").write_text(json.dumps(to_json(summary), indent=1))
    return summary


CAVEATS = [
    "dH/du is a central finite difference of backend Hamiltonians at displaced supercells (the study used autograd).",
    "Histograms are for display; lambda, moments, Tc and rho use the exact discrete mode weights.",
    "mu* values are explicit assumptions, not calculated or fitted.",
    "Tc is an isotropic Allen-Dynes estimate; no Eliashberg solution or anisotropic pairing.",
    "rho_e-ph is the scalar harmonic electron-phonon contribution; electron-electron and magnetic scattering are "
    "absent and the scalar trace is not a tensor component. The optional residual rho0 is a user input added by "
    "Matthiessen's rule and shown as a separate curve; it is not calculated.",
    "Harmonic MACE phonons at fixed geometry: no thermal expansion, anharmonicity or Born-charge correction.",
]


def to_json(obj):
    return json.loads(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
