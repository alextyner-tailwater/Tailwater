"""Ballistic NEGF transport (Caroli + recursive Green's function) on Tailwater principal-layer blocks.

The device is a stack of principal layers along the transport direction: ``n_device`` copies of the
lead layer (H00, H01), each with its own on-site potential (gate barrier, linear bias drop, Anderson
disorder), between two semi-infinite leads made of the same layer, rigidly shifted by +V/2 (left)
and -V/2 (right). For one energy and one transverse k-point,

    G_N1 by the recursive Green's function, Sigma_L / Sigma_R from the lead surface Green's functions,
    T(E) = Tr[Gamma_R G_N1 Gamma_L G_N1^dagger]   (also T_RL, the reciprocity check)

Lead self-energies come from one of two engines:

* ``kwant``    kwant.physics.selfenergy (SVD-stabilised mode decomposition), CPU, in-process;
* ``quatrex``  qttools Spectral OBC with a Beyn contour NEVP (QuaTrEx), on numpy or CuPy (GPU).

This module imports only numpy at load time, so the QuaTrEx worker (a different Python) can use it.
Energies are in eV relative to the model's E_F; T is per transverse cell (spinful orbitals: no spin
factor), and current is I = (e^2/h) * integral T(E) [f_L - f_R] dE with e^2/h = 38.74 uS.
"""
from __future__ import annotations

import numpy as np

G0_SIEMENS = 3.874045865e-5        # e^2/h (spin-resolved channel)


# ---------------------------------------------------------------- potential profile
def layer_potentials(n_device, n_cells_per_layer, nw_cell, bias=0.0, gate=0.0, gate_from=0.35, gate_to=0.65,
                     disorder=0.0, seed=0):
    """Per-orbital on-site shift for every device layer -> array (n_device, n_cells_per_layer * nw_cell).

    The bias drops linearly from +V/2 at the left lead to -V/2 at the right lead (cell-resolved);
    the gate adds a flat barrier (or well, if negative) on the cells between the fractional positions
    gate_from..gate_to; disorder adds uniform random on-site energies in [-W/2, W/2]."""
    n_cells = n_device * n_cells_per_layer
    x = (np.arange(n_cells) + 0.5) / n_cells                    # cell centres, 0..1 along the device
    u = bias / 2.0 - bias * x
    if gate:
        u = u + gate * ((x >= gate_from) & (x <= gate_to))
    u = np.repeat(u, nw_cell).reshape(n_device, n_cells_per_layer * nw_cell)
    if disorder:
        rng = np.random.default_rng(seed)
        u = u + disorder * (rng.random(u.shape) - 0.5)
    return u


# ---------------------------------------------------------------- lead self-energies
def sigma_kwant(h00, h01, e, u_lead, side):
    import kwant.physics
    n = h00.shape[0]
    h_cell = h00 + (u_lead - e) * np.eye(n)
    # kwant's h_hop is H[lead cell, attached cell]; verified: pristine T == kwant mode count, == QuaTrEx
    h_hop = h01 if side == "left" else h01.conj().T
    # kwant's mode solver is unstable when the layer coupling has near-zero singular values (Si, 32 orbitals: down to
    # 4e-7 eV at some k): it raises "Numbers of left- and right-propagating modes differ" or, worse, returns a wrong
    # self-energy. Dropping the channels below 1e-5 of the largest (an H change of ~1e-5 eV) keeps T integer.
    return kwant.physics.selfenergy(h_cell, _drop_null_coupling(h_hop))


def _drop_null_coupling(h, rel=1e-5):
    """h with its singular values below rel x the largest set to zero."""
    u, s, vh = np.linalg.svd(h)
    s = np.where(s > rel * s[0], s, 0.0)
    return (u * s) @ vh


class QuatrexOBC:
    """qttools Spectral(Beyn) boundary conditions; xp is numpy or cupy."""

    # Below this many orbitals per layer the exact NEVP (all 2N eigenvalues) is cheap, and Beyn's contour can miss
    # eigenvalues on small or unusual leads (wrong Sigma without an error), so small leads use Full.
    FULL_BELOW = 256

    def __init__(self, n, m_0=None, r_o=10.0, r_i=0.9, num_quad_points=40, contour_batch_size=8, gpu=False,
                 nevp="auto"):
        from qttools.boundary_conditions.obc import Spectral
        from qttools.nevp import Beyn, Full
        if nevp not in ("auto", "beyn", "full"):
            raise ValueError(f"nevp must be 'auto', 'beyn' or 'full', not {nevp!r}")
        self.nevp = "full" if nevp == "full" or (nevp == "auto" and n < self.FULL_BELOW and not m_0) else "beyn"
        if self.nevp == "full":
            self.obc = Spectral(nevp=Full())
            self.m_0 = None
            return
        m0 = int(min(n // 2, 2048)) if not m_0 else int(min(m_0, n))
        kw = dict(r_o=r_o, r_i=r_i, m_0=m0, num_quad_points=num_quad_points, contour_batch_size=contour_batch_size)
        if gpu:
            kw.update(num_threads_contour=256)
        self.obc = Spectral(nevp=Beyn(**kw))
        self.m_0 = m0

    def sigma(self, h00, h01, e, u_lead, side, eta=1e-8, xp=np):
        n = h00.shape[0]
        a_ii = (e + 1j * eta - u_lead) * xp.eye(n, dtype=complex) - xp.asarray(h00)
        a_ij = -xp.asarray(h01)
        a_ji = -xp.asarray(h01).conj().T
        # direction lives in the tuple order (sub, diag, super); swapping it is silent and wrong
        if side == "left":
            g = self.obc((a_ji[None], a_ii[None], a_ij[None]), "left")[0]
            return a_ji @ g @ a_ij
        g = self.obc((a_ij[None], a_ii[None], a_ji[None]), "right")[0]
        return a_ij @ g @ a_ji


# ---------------------------------------------------------------- RGF + Caroli
def transmission(h00, h01, u_dev, e, sig_l, sig_r, eta=1e-8, xp=np):
    """T_LR, T_RL for one energy. u_dev: (n_device, n) per-orbital potentials."""
    h00 = xp.asarray(h00); h01 = xp.asarray(h01); u_dev = xp.asarray(u_dev)
    n = h00.shape[0]
    eye = xp.eye(n, dtype=complex)
    hd = h01.conj().T                                           # H_{i, i-1}
    nd = u_dev.shape[0]
    g = None
    G_i1 = None
    for i in range(nd):
        a = (e + 1j * eta) * eye - h00 - xp.diag(u_dev[i])
        if i == 0:
            a = a - sig_l
        else:
            a = a - hd @ g @ h01
        if i == nd - 1:
            a = a - sig_r
        g = xp.linalg.inv(a)
        G_i1 = g if i == 0 else g @ hd @ G_i1
    gam_l = 1j * (sig_l - sig_l.conj().T)
    gam_r = 1j * (sig_r - sig_r.conj().T)
    return float(xp.real(xp.trace(gam_r @ G_i1 @ gam_l @ G_i1.conj().T)))


def transmission_rl(h00, h01, u_dev, e, sig_l, sig_r, eta=1e-8, xp=np):
    """T_RL by running the recursion from the right (independent check of the OBCs)."""
    h00 = xp.asarray(h00); h01 = xp.asarray(h01); u_dev = xp.asarray(u_dev)
    n = h00.shape[0]
    eye = xp.eye(n, dtype=complex)
    nd = u_dev.shape[0]
    g = None
    G_iN = None
    for j, i in enumerate(range(nd - 1, -1, -1)):
        a = (e + 1j * eta) * eye - h00 - xp.diag(u_dev[i])
        if j == 0:
            a = a - sig_r
        else:
            a = a - h01 @ g @ h01.conj().T
        if i == 0:
            a = a - sig_l
        g = xp.linalg.inv(a)
        G_iN = g if j == 0 else g @ h01 @ G_iN
    gam_l = 1j * (sig_l - sig_l.conj().T)
    gam_r = 1j * (sig_r - sig_r.conj().T)
    return float(xp.real(xp.trace(gam_l @ G_iN @ gam_r @ G_iN.conj().T)))


def fermi(e, mu, kT):
    if kT <= 0:
        return (e <= mu).astype(float)
    return 0.5 * (1 - np.tanh((e - mu) / (2 * kT)))


def current(energies, T, bias, kT=0.0259):
    """Landauer current (A) for the bias window; T sampled on `energies` (eV)."""
    e = np.asarray(energies)
    w = fermi(e, bias / 2.0, kT) - fermi(e, -bias / 2.0, kT)
    from ._compat import trapezoid
    return G0_SIEMENS * float(trapezoid(np.asarray(T) * w, e))


# ---------------------------------------------------------------- one full scan (used by both engines)
def scan(blocks, u_dev, u_left, u_right, energies, engine="kwant", progress=print, check_reciprocity=True,
         eta=1e-8, obc_opts=None, gpu=False):
    """blocks: list over k of (H00, H01). Returns dict(T [nk, nE], T_rl [nk, nE])."""
    xp = np
    if gpu:
        import cupy as xp                                       # noqa: F811
    nk, ne = len(blocks), len(energies)
    T = np.zeros((nk, ne))
    Trl = np.full((nk, ne), np.nan)
    obc = None
    for ik, (h00, h01) in enumerate(blocks):
        if engine == "quatrex" and obc is None:
            obc = QuatrexOBC(h00.shape[0], gpu=gpu, **(obc_opts or {}))
            how = "exact NEVP" if obc.nevp == "full" else f"Beyn OBC, m_0 = {obc.m_0}"
            progress(f"QuaTrEx {how}: N = {h00.shape[0]}, {'GPU (CuPy)' if gpu else 'CPU (numpy)'}")
        for ie, e in enumerate(energies):
            if engine == "quatrex":
                s_l = obc.sigma(h00, h01, e, u_left, "left", eta=eta, xp=xp)
                s_r = obc.sigma(h00, h01, e, u_right, "right", eta=eta, xp=xp)
            else:
                s_l = sigma_kwant(h00, h01, e, u_left, "left")
                s_r = sigma_kwant(h00, h01, e, u_right, "right")
            T[ik, ie] = transmission(h00, h01, u_dev, e, xp.asarray(s_l), xp.asarray(s_r), eta=eta, xp=xp)
            if check_reciprocity:
                Trl[ik, ie] = transmission_rl(h00, h01, u_dev, e, xp.asarray(s_l), xp.asarray(s_r), eta=eta, xp=xp)
        progress(f"  k-point {ik + 1}/{nk} done")
    return dict(T=T, T_rl=Trl)


# =====================================================================================================================
# Device builder (the desktop app's Quantum transport tab, as an object)
# =====================================================================================================================
def transport_matrix(axis=None, miller=None, structure=None, setting="conventional"):
    """3x3 integer matrix whose row 2 is the transport direction and rows 0, 1 the transverse ones (rows in units
    of the input cell). Give a cell ``axis`` (0, 1, 2) or Miller indices (needs ``structure``)."""
    if axis is not None:
        i = int(axis)
        others = [x for x in range(3) if x != i]
        M = np.eye(3, dtype=int)[others + [i]]
        if np.linalg.det(M) < 0:
            M = M[[1, 0, 2]]
        return M
    if miller is None or structure is None:
        raise ValueError("Give axis=, or miller= with structure=.")
    from .structure import surface_frame
    return np.asarray(surface_frame(structure, miller, setting)["matrix"], int)


class Device:
    """Two-terminal device: ``n_device`` principal layers of the bulk crystal between two semi-infinite leads of
    the same material, along a transport direction, with optional gate, bias drop and Anderson disorder.

        dev = Device(hr, axis=2, n_device=20, width=(1, 1), periodic=(True, True), nk=8)
        dev.set_gate(0.3, 0.35, 0.65); dev.set_bias(0.1); dev.set_disorder(0.2, seed=1)
        r = dev.transmission(np.linspace(-1, 1, 201))      # dict: energies, T (k-avg), Tk, T_rl, reciprocity
        I = dev.current(r)                                 # Landauer current (A) for the set bias
        dev.current_map(0.0, "map.png")                    # kwant streamlines (needs kwant)

    The principal layer spans as many cells as the longest hop reaches along transport (computed automatically).
    Engines: "kwant" (CPU, in-process) or "quatrex" (qttools Beyn OBC; numpy or CuPy GPU)."""

    def __init__(self, hr, axis=2, miller=None, structure=None, setting="conventional", n_device=10,
                 width=(1, 1), periodic=(True, True), nk=1):
        from .hr import as_hr
        from .wannier_wizard import _SparseLayerBlocks
        self.hr = as_hr(hr)
        self.M = transport_matrix(axis=axis if miller is None else None, miller=miller, structure=structure,
                                  setting=setting)
        self.width = [max(1, int(width[0])), max(1, int(width[1]))]
        self.periodic = [bool(periodic[0]), bool(periodic[1])]
        self.n_device = int(n_device)
        Mw = np.diag([self.width[0], self.width[1], 1]) @ self.M
        lb = _SparseLayerBlocks(self.hr, Mw, n_layers=1)
        self.L = max(1, lb.max_perp)
        lb.n_layers = self.L
        for ax in (0, 1):                                  # finite transverse direction: cut the periodicity
            if not self.periodic[ax]:
                for n, (flat, Rp, v) in list(lb._by_n.items()):
                    keep = Rp[:, ax] == 0
                    lb._by_n[n] = (flat[keep], Rp[keep], v[keep])
        self.layers = lb
        nk = max(1, int(nk))
        axes = [np.arange(nk) / nk if self.periodic[ax] else np.zeros(1) for ax in (0, 1)]
        self.kpoints = np.array([[a, b, 0.0] for a in axes[0] for b in axes[1]])
        self.bias = 0.0
        self.gate = (0.0, 0.35, 0.65)
        self.disorder = (0.0, 0)

    @property
    def orbitals_per_layer(self):
        return int(self.layers.nw * self.L)

    def __repr__(self):
        return (f"Device(transport={self.M[2].tolist()}, principal layer {self.L} cell(s) = "
                f"{self.orbitals_per_layer} orbitals, {self.n_device} layers, {len(self.kpoints)} k-points)")

    def set_bias(self, V):
        """Linear potential drop V (volts) across the device; leads shifted by +V/2 (left) and -V/2 (right)."""
        self.bias = float(V)
        return self

    def set_gate(self, V, start=0.35, stop=0.65):
        """Rigid on-site shift V (eV) over the fraction [start, stop) of the device."""
        self.gate = (float(V), float(start), float(stop))
        return self

    def set_disorder(self, W, seed=0):
        """Anderson disorder: uniform on-site energies in [-W/2, W/2] per device orbital."""
        self.disorder = (float(W), int(seed))
        return self

    def potentials(self):
        g, f0, f1 = self.gate
        return layer_potentials(self.n_device, self.L, int(self.layers.nw), bias=self.bias, gate=g, gate_from=f0,
                                gate_to=f1, disorder=self.disorder[0], seed=self.disorder[1])

    def blocks(self, k):
        """(H00, H01) principal-layer blocks at transverse fractional k."""
        return self.layers.blocks(np.asarray(k, float))

    def transmission(self, energies, engine="kwant", progress=None, check_reciprocity=True, eta=1e-8,
                     obc_opts=None, gpu=False, kT=0.0259):
        """T(E) per transverse cell (k-averaged), the per-k T, the reverse-direction T (reciprocity check) and,
        with a bias, the Landauer current."""
        energies = np.asarray(energies, float)
        blocks = [self.blocks(k) for k in self.kpoints]
        r = scan(blocks, self.potentials(), self.bias / 2, -self.bias / 2, energies, engine=engine,
                 progress=progress or (lambda *_: None), check_reciprocity=check_reciprocity, eta=eta,
                 obc_opts=obc_opts, gpu=gpu)
        T, Trl = np.asarray(r["T"]), np.asarray(r["T_rl"])
        Tavg = T.mean(axis=0)
        recip = float(np.nanmax(np.abs(T - Trl))) if np.isfinite(Trl).any() else None
        e0 = int(np.argmin(np.abs(energies)))
        out = dict(energies=energies, T=Tavg, Tk=T, T_rl=np.nanmean(Trl, axis=0) if np.isfinite(Trl).any() else Trl,
                   kpoints=self.kpoints, reciprocity=recip, conductance_S=float(Tavg[e0] * G0_SIEMENS),
                   bias=self.bias, orbitals_per_layer=self.orbitals_per_layer, engine=engine)
        out["current_A"] = current(energies, Tavg, self.bias, kT=kT) if self.bias else None
        return out

    def current(self, result, kT=0.0259):
        """Landauer current (A) for this device's bias from a :meth:`transmission` result."""
        return current(result["energies"], result["T"], self.bias, kT=kT)

    def current_map(self, energy, out_png, kind="current", from_lead="left", density=1.6, linewidth=0.7,
                    title=None, max_sites=8000):
        """kwant-style current streamlines (``kind="current"``) or scattering-state density at one energy, at the
        transverse Gamma point. Returns {modes, sites, file}."""
        from . import negf_current as NC
        from .wannier_wizard import _sub_cell_offsets
        lb, L = self.layers, self.L
        nd = self.n_device
        if lb.nw * L * nd > max_sites:
            raise ValueError(f"{lb.nw * L * nd} orbital sites is too many to visualise (max {max_sites}).")
        if self.hr.positions is None or self.hr.cell is None:
            raise ValueError("Current maps need orbital positions and a cell.")
        H00, H01 = [np.asarray(x) for x in lb.blocks(np.zeros(3))]
        nw0 = int(self.hr.num_wann)
        Mw = np.diag([self.width[0], self.width[1], 1]) @ self.M
        offs = _sub_cell_offsets(Mw)[0]
        cell, opos = np.asarray(self.hr.cell), np.asarray(self.hr.positions)
        uc2 = np.asarray(lb.uc)[2]
        cart = np.array([opos[(i % lb.nw) % nw0] + np.asarray(offs[(i % lb.nw) // nw0]) @ cell + (i // lb.nw) * uc2
                         for i in range(lb.nw * L)])
        pos2d = NC._project(cart, uc2)
        fsyst = NC.build_system(H00, H01, pos2d, float(np.linalg.norm(uc2)) * L, nd, u_dev=self.potentials())
        lead = {"left": 0, "right": 1, "both": 2}.get(from_lead, 0)
        info = NC.plot(fsyst, float(energy), str(out_png), kind=kind, from_lead=lead, density=density,
                       linewidth=linewidth, title=title or f"{kind} at E = {energy:+.3f} eV")
        info["file"] = str(out_png)
        return info
