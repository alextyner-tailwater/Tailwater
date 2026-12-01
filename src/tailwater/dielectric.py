"""Static dielectric tensor eps_0 = eps_inf + eps_ionic of an insulator, and Born effective charges — the Dielectric
tab of the desktop app.

    client = tailwater.Client(hop_threshold=-1.0)                    # uncut H once the server supports it
    ph = tailwater.phonons.gamma_phonons(atoms, calc, supercell=(3, 3, 4), relax="atoms")
    r = static(ph.structure(), client, phonons=ph, nk=12)          # DielectricResult
    print(r.summary())
    born = born_charges(atoms, client, deltas=(0.01, 0.02))       # BornResult (Z*, ASR, per-delta)
    born_charges(atoms, client, dry_run=True)                      # {"total": 27, "new": 27, ...} API calls

* eps_inf: Kubo interband optical conductivity of H(R) (WannierBerri), extrapolated to omega -> 0.
* Z*: Berry phase (King-Smith–Vanderbilt) of the occupied manifold under +-delta displacements of the
  symmetry-inequivalent atoms (spglib), differenced per k-string before averaging, extrapolated in 1/delta (a
  single delta overestimates Z* through the ``|H|`` pruning artifact), sign fixed by the acoustic sum rule.
* eps_ionic = (e^2 / eps0 V) sum_m Zt_m Zt_m^T / w_m^2 over the optical Gamma modes (TO from an MLIP / DFPT).

Every Hamiltonian is requested from ``hamiltonian`` (a Client or any callable structure -> SparseHR); displaced
Hamiltonians are re-homed onto the undisplaced orbital positions so an atom wrapped across a cell face between +delta
and -delta cannot add a spurious Berry-phase jump.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from scipy.constants import atomic_mass, elementary_charge as _e, epsilon_0

from .conventions import THZ_TO_CM, THZ_TO_MEV
from .hr import HkBatch, as_hr

__all__ = ["ZION", "valence_electrons", "align_to_reference", "band_edges", "eps_inf", "born_charges", "BornResult",
           "eps_ionic", "ionic_charges", "static", "DielectricResult", "displaced_structures"]

# valence electrons per element in Tailwater's pseudo-atomic basis (= occupied SPINOR states per atom)
ZION = {"H": 1, "Li": 3, "Be": 4, "B": 3, "C": 4, "N": 5, "O": 6, "F": 7,
        "Na": 9, "Mg": 10, "Al": 3, "Si": 4, "P": 5, "S": 6, "Cl": 7,
        "K": 9, "Ca": 10, "Ti": 12, "V": 13, "Cr": 14, "Mn": 15, "Fe": 16,
        "Co": 17, "Ni": 18, "Cu": 19, "Zn": 20, "Ga": 13, "Ge": 14, "As": 15,
        "Se": 16, "Br": 7, "Rb": 9, "Sr": 10, "Y": 11, "Zr": 12, "Nb": 13,
        "Mo": 14, "Ru": 16, "Rh": 17, "Pd": 18, "Ag": 19, "Cd": 20, "In": 13,
        "Sn": 14, "Sb": 15, "Te": 16, "I": 7, "Cs": 9, "Ba": 10, "Hf": 12,
        "Ta": 13, "W": 14, "Re": 15, "Os": 16, "Ir": 17, "Pt": 18, "Au": 19,
        "Hg": 20, "Tl": 13, "Pb": 14, "Bi": 15,
        "Sc": 11, "La": 11, "Lu": 11, "Ho": 11, "Pr": 11, "Tc": 15, "Po": 16,
        "He": 2, "Ne": 8, "Ar": 8, "Kr": 8, "Xe": 8, "Rn": 18}


def _symbols(st):
    from .structure import to_pymatgen
    return [s.specie.symbol for s in to_pymatgen(st)]


def valence_electrons(structure) -> int:
    """Total valence electron count = number of occupied spinor bands (from :data:`ZION`)."""
    syms = _symbols(structure)
    missing = sorted(set(syms) - set(ZION))
    if missing:
        raise KeyError(f"no valence count for {missing}; pass n_occ= explicitly")
    return int(sum(ZION[s] for s in syms))


# ------------------------------------------------------------------ geometry consistency
def align_to_reference(hr, ref_reduced):
    """Re-home every orbital to the periodic image nearest ``ref_reduced`` (reduced coordinates, one row per
    orbital), moving hops with it (R' = R + n_j - n_i). Use it to make Hamiltonians of slightly displaced
    structures share the reference's orbital images."""
    from .conventions import reduced_positions
    from .sparse import SparseHR
    hr = as_hr(hr)
    tau = reduced_positions(hr)
    n = np.round(tau - np.asarray(ref_reduced, float)).astype(int)
    if not n.any():
        return hr
    Rs = hr.Rs + n[hr.cols] - n[hr.rows]
    out = SparseHR(hr.num_wann, hr.on_site, hr.rows, hr.cols, Rs, hr.vals, cell=hr.cell,
                   positions=(tau - n) @ np.asarray(hr.cell, float), basis=hr.basis, meta=hr.meta)
    return out


class _Conv1:
    """H(k) in the Wannier-centre (convention 1) gauge for Berry phases."""

    def __init__(self, hr):
        from .conventions import reduced_positions
        self.hr = as_hr(hr)
        self.hk = HkBatch(self.hr)
        self.tau = reduced_positions(self.hr)

    def __call__(self, ks):
        ks = np.atleast_2d(np.asarray(ks, float))
        H = self.hk(ks)
        D = np.exp(2j * np.pi * (ks @ self.tau.T))
        return np.conj(D)[:, :, None] * H * D[:, None, :]


def band_edges(hr, n_occ: int, nk: int = 6):
    """(VBM, CBM, mid-gap mu) for ``n_occ`` occupied states on an nk^3 mesh."""
    from .conventions import kmesh
    from .hr import eig
    E = eig(hr, kmesh(nk))
    vbm, cbm = float(E[:, n_occ - 1].max()), float(E[:, n_occ].min())
    return vbm, cbm, 0.5 * (vbm + cbm)


def _filling(hr, nk=4, tol=0.05):
    from .conventions import kmesh
    from .hr import eig
    E = eig(hr, kmesh(nk))
    return int(np.median((E <= tol).sum(1)))


# ------------------------------------------------------------------ eps_inf
def eps_inf(hr, mu: Optional[float] = None, n_occ: Optional[int] = None, nk: int = 12, eta: float = 0.05,
            omega=(0.05, 0.30, 0.60, 0.90, 1.20)) -> np.ndarray:
    """High-frequency (clamped-ion) dielectric tensor from the Kubo interband conductivity (WannierBerri
    OpticalConductivity is complex, so eps1 comes directly: eps = 1 + i sigma / (eps0 omega)), extrapolated to
    omega -> 0 quadratically in omega^2. ``mu`` defaults to mid-gap at the model's own filling."""
    import wannierberri as wb
    from wannierberri.calculators.dynamic import OpticalConductivity
    from scipy.constants import hbar
    from .transport import _fft_grid, _wb_run, to_wannierberri
    hr = as_hr(hr)
    if mu is None:
        n_occ = n_occ or _filling(hr)
        _, _, mu = band_edges(hr, n_occ)
    om = np.asarray(omega, float)
    sysR = to_wannierberri(hr, spin=False, berry=True)
    nkv = [int(nk)] * 3
    res = _wb_run(wb, sysR, wb.Grid(sysR, NK=nkv, NKFFT=_fft_grid(nkv)),
                  {"o": OpticalConductivity(Efermi=np.array([mu]), omega=om, smr_fixed_width=eta)})
    sig = np.asarray(res.results["o"].data)[0]
    den = (epsilon_0 * om * _e / hbar)[:, None, None]
    eps = np.eye(3) + 1j * sig / den
    T = np.array([(t.real + t.real.T) / 2 for t in eps])
    return np.array([[np.polyval(np.polyfit(om ** 2, T[:, a, b], 2), 0.0) for b in range(3)] for a in range(3)])


# ------------------------------------------------------------------ Born charges
def _string_phases(H1, nocc, alpha, N=24, Nperp=4):
    """Raw Berry phase of each perpendicular k-string (not averaged, not wrapped)."""
    Lam = np.exp(2j * np.pi * H1.tau[:, alpha])
    per = [x for x in (0, 1, 2) if x != alpha]
    out = []
    for i1 in range(Nperp):
        for i2 in range(Nperp):
            ks = np.zeros((N, 3))
            ks[:, alpha] = np.arange(N) / N
            ks[:, per[0]] = i1 / Nperp
            ks[:, per[1]] = i2 / Nperp
            U = np.linalg.eigh(H1(ks))[1][:, :, :nocc]
            Uc = np.concatenate([U, (np.conj(Lam)[:, None] * U[0])[None]], axis=0)   # periodic gauge
            out.append(sum(np.angle(np.linalg.slogdet(Uc[j].conj().T @ Uc[j + 1])[0]) for j in range(N)))
    return np.array(out)


def _all_phases(hr, nocc, N=24, Nperp=4):
    H1 = _Conv1(hr)
    return np.stack([_string_phases(H1, nocc, a, N, Nperp) for a in range(3)])


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _symmetry(structure, symprec):
    import spglib
    from .structure import to_pymatgen
    st = to_pymatgen(structure)
    A = np.asarray(st.lattice.matrix)
    frac = np.asarray(st.frac_coords)
    ds = spglib.get_symmetry_dataset((A, frac, [s.Z for s in st.species]), symprec=symprec)
    get = (lambda k: ds[k]) if isinstance(ds, dict) else (lambda k: getattr(ds, k))
    rot, tra, eq = np.asarray(get("rotations")), np.asarray(get("translations")), np.asarray(get("equivalent_atoms"))
    reps = sorted(set(eq.tolist()))
    W = [A.T @ R @ np.linalg.inv(A.T) for R in rot]
    perm = []
    for g, R in enumerate(rot):
        new = (frac @ R.T) + tra[g]
        perm.append([int(np.argmin(np.linalg.norm(((frac - x) - np.round(frac - x)) @ A, axis=1))) for x in new])
    return st, A, reps, W, np.array(perm), eq, str(get("international"))


def _propagate(Z, reps, perm, W):
    """Symmetrise the representatives over their site group, then fill the orbit."""
    out = np.zeros_like(Z)
    cnt = np.zeros(len(Z))
    for g in range(len(perm)):
        for r in reps:
            j = perm[g][r]
            out[j] += W[g] @ Z[r] @ W[g].T
            cnt[j] += 1
    return out / cnt[:, None, None]


def displaced_structures(structure, deltas=(0.01, 0.02), symprec: float = 1e-4, inequivalent_only: bool = True):
    """The +-delta Cartesian displacements a Born-charge run needs: list of (delta, atom, beta, sign, Structure)."""
    st, A, reps, W, perm, eq, sg = _symmetry(structure, symprec)
    atoms = reps if inequivalent_only else list(range(len(st)))
    out = []
    for D in np.atleast_1d(np.asarray(deltas, float)):
        for r in atoms:
            for beta in range(3):
                for sgn in (+1, -1):
                    s2 = st.copy()
                    v = [0.0, 0.0, 0.0]
                    v[beta] = sgn * float(D)
                    s2.translate_sites([r], v, frac_coords=False, to_unit_cell=False)
                    out.append((float(D), int(r), beta, sgn, s2))
    return out


@dataclass
class BornResult:
    Z: np.ndarray                       # (nat, 3, 3) Cartesian, Z[i, alpha, beta] = dP_alpha / du_beta
    asr: float                          # |tr sum_i Z_i| / 3 / total ionic charge
    sign: float
    zion: List[float]
    symbols: List[str]
    spacegroup: str
    inequivalent: List[int]
    per_delta: List[dict] = field(default_factory=list)
    extrapolated: bool = True

    @property
    def iso(self):
        return [float(np.trace(z)) / 3 for z in self.Z]

    @property
    def principal(self):
        return [np.linalg.eigvalsh(0.5 * (z + z.T)).tolist() for z in self.Z]

    def summary(self) -> str:
        lines = [f"Born charges ({self.spacegroup}; acoustic sum rule {100 * self.asr:.3f}%"
                 + ("; extrapolated 1/delta -> 0)" if self.extrapolated else ")")]
        for i, (s, z) in enumerate(zip(self.symbols, self.Z)):
            lines.append(f"  {s}{i}: iso {np.trace(z) / 3:+.3f}   diag {np.round(np.diag(z), 3).tolist()}   "
                         f"principal {np.round(np.linalg.eigvalsh(0.5 * (z + z.T)), 3).tolist()}")
        return "\n".join(lines)

    def as_dict(self):
        return dict(Z=np.asarray(self.Z).tolist(), iso=self.iso, principal=self.principal, asr=self.asr,
                    sign=self.sign, zion=list(self.zion), symbols=self.symbols, spacegroup=self.spacegroup,
                    inequivalent=self.inequivalent, per_delta=self.per_delta, extrapolated=self.extrapolated)

    def save(self, path, **kw):
        from .results import save_result
        return save_result(path, "born", self.as_dict(), **kw)


def ionic_charges(hr, structure, n_occ: int, nk: int = 4) -> List[int]:
    """Ionic (valence) charge per atom as the MODEL counts it: the :data:`ZION` table when it adds up to the
    filling, else rounded Loewdin occupations of the occupied manifold."""
    syms = _symbols(structure)
    try:
        if sum(ZION[s] for s in syms) == n_occ:
            return [ZION[s] for s in syms]
    except KeyError:
        pass
    from .conventions import kmesh
    from .hr import eig
    from .lineup import orbital_atom_map
    from .structure import to_ase
    hr = as_hr(hr)
    aoo = orbital_atom_map(hr, to_ase(structure))
    w = np.zeros(len(syms))
    ks = kmesh(nk)
    E, V = eig(hr, ks, vectors=True)
    for v in V:
        np.add.at(w, aoo, (np.abs(v[:, :n_occ]) ** 2).sum(1))
    z = np.round(w / len(ks)).astype(int).tolist()
    if sum(z) != n_occ:
        raise ValueError(f"Could not split the {n_occ} occupied states over the atoms for the sum rule; pass zion=.")
    return z


def born_charges(structure, hamiltonian=None, n_occ: Optional[int] = None, deltas=(0.01, 0.02), N: int = 24,
                 Nperp: int = 4, zion: Optional[Sequence[float]] = None, symprec: float = 1e-4,
                 base_hr=None, dry_run: bool = False, max_workers: int = 4, strict: bool = True, log=None):
    """Born effective charges Z*[atom, alpha, beta] (Cartesian) by the Berry phase.

    hamiltonian : a :class:`tailwater.Client` or any callable structure -> SparseHR (default: ``Client()``).
    Costs ``1 + 6 * n_inequivalent * len(deltas)`` Hamiltonians (cached by the Client); ``dry_run=True`` returns
    that cost without computing. Several ``deltas`` are required for the 1/delta extrapolation (a single one warns).
    ``strict`` raises if the acoustic sum rule is violated by more than 10 %."""
    from .api import resolve_hamiltonian_source
    from .conventions import reduced_positions
    log = log or (lambda *_: None)
    src = resolve_hamiltonian_source(hamiltonian)
    st, A, reps, W, perm, eq, sg = _symmetry(structure, symprec)
    nat = len(st)
    syms = [s.specie.symbol for s in st]
    deltas = np.atleast_1d(np.asarray(deltas, float))
    plan = displaced_structures(st, deltas, symprec)
    if dry_run:
        c = src.cost([st] + [p[-1] for p in plan])
        c.update(spacegroup=sg, inequivalent=reps, per_displacement=1 + 6 * len(reps))
        return c
    log(f"space group {sg}: {nat} atoms -> {len(reps)} inequivalent ({6 * len(reps)} Hamiltonians per delta)")
    if len(deltas) < 2:
        import warnings
        warnings.warn("a single delta cannot remove the 1/delta pruning artifact; Z* may be overestimated")
    base = as_hr(base_hr) if base_hr is not None else src(st)
    n_occ = int(n_occ) if n_occ else _filling(base)
    zion = np.asarray(ionic_charges(base, st, n_occ) if zion is None else zion, float)
    ref = reduced_positions(base)
    hrs = src.many([p[-1] for p in plan], max_workers=max_workers) if hasattr(src, "many") else [src(p[-1]) for p in plan]
    phases = {}
    for (D, r, beta, sgn, _), h in zip(plan, hrs):
        h = align_to_reference(h, ref)
        phases[(D, r, beta, sgn)] = _all_phases(h, n_occ, N, Nperp)
    dP_of = []
    for D in deltas:
        dP = np.zeros((nat, 3, 3))
        for r in reps:
            for beta in range(3):
                dd = _wrap(phases[(float(D), r, beta, +1)] - phases[(float(D), r, beta, -1)])   # per string, wrap
                dP[r, :, beta] = (dd.mean(axis=1) / (2 * np.pi) / (2 * D)) @ A
        dP_of.append(dP)
    if len(deltas) > 1:
        x = 1.0 / deltas
        stack = np.array(dP_of)
        dP = np.zeros((nat, 3, 3))
        for i in range(nat):
            for a in range(3):
                for b in range(3):
                    dP[i, a, b] = np.polyfit(x, stack[:, i, a, b], 1)[1]
    else:
        dP = dP_of[0]
    best = None
    for sign in (+1.0, -1.0):
        Z = np.zeros((nat, 3, 3))
        for r in reps:
            Z[r] = sign * dP[r] + zion[r] * np.eye(3)
        Zf = _propagate(Z, reps, perm, W)
        asr = abs(np.trace(Zf.sum(axis=0))) / 3 / zion.sum()
        if best is None or asr < best[0]:
            best = (asr, Zf, sign)
    asr, Z, sign = best
    per = []
    for D, dPd in zip(deltas, dP_of):
        Zd = np.zeros((nat, 3, 3))
        for r in reps:
            Zd[r] = sign * dPd[r] + zion[r] * np.eye(3)
        per.append(dict(delta=float(D), Z=_propagate(Zd, reps, perm, W).tolist()))
    if strict and asr > 0.10:
        raise RuntimeError(f"acoustic sum rule violated by {100 * asr:.1f}%; Z* is unreliable")
    return BornResult(Z, float(asr), float(sign), zion.tolist(), syms, sg, [int(r) for r in reps], per,
                      len(deltas) > 1)


# ------------------------------------------------------------------ eps_ionic
def eps_ionic(Z, phonons, soft: str = "stop", threshold_cm: float = 20.0):
    """Lattice contribution and per-mode table.

    soft : "stop" raises on imaginary optical modes; "exclude" drops optical modes below ``threshold_cm``.
    Returns ``(eps_ionic 3x3, modes)`` with per-mode cm^-1, meV, kind, d_eps (3x3) and its average."""
    Z = np.asarray(Z, float)
    freq, ev, masses = np.asarray(phonons.freq_THz), np.asarray(phonons.eigvec), np.asarray(phonons.masses)
    nat = len(masses)
    V = abs(np.linalg.det(np.asarray(phonons.cell))) * 1e-30
    Zc = Z - Z.sum(axis=0)[None] / nat                    # enforce the sum rule exactly
    sm = np.sqrt(masses * atomic_mass)
    f_cm = freq * THZ_TO_CM
    acoustic = set(np.argsort(np.abs(freq))[:3].tolist())
    bad = [i for i in range(len(freq)) if i not in acoustic and f_cm[i] < (threshold_cm if soft == "exclude" else 0.0)]
    if bad and soft == "stop":
        raise ValueError(f"Imaginary optical mode(s) at {', '.join(f'{f_cm[i]:.1f}' for i in bad)} cm^-1: eps_ionic is "
                         "not defined for an unstable lattice in the harmonic picture (try SCPH, a fixed experimental "
                         "cell, imported DFT phonons, or soft='exclude').")
    harm = phonons.meta.get("harmonic_cm")
    T, modes = np.zeros((3, 3)), []
    for m in range(len(freq)):
        u = ev[:, m].reshape(nat, 3) / sm[:, None]
        Zt = np.einsum("kag,kg->a", Zc, u).real * _e
        if m in acoustic:
            kind, de = "acoustic", np.zeros((3, 3))
        elif m in bad:
            kind, de = "excluded (soft)", np.zeros((3, 3))
        else:
            w = 2 * np.pi * freq[m] * 1e12
            de = np.outer(Zt, Zt) / (w ** 2) / (epsilon_0 * V)
            kind = "IR-active" if np.trace(de) > 1e-3 else "IR-inactive"
        T += de
        modes.append(dict(cm=float(f_cm[m]), meV=float(freq[m] * THZ_TO_MEV), kind=kind,
                          cm_harmonic=(float(harm[m]) if harm else None), d_eps=de.tolist(),
                          d_eps_avg=float(np.trace(de)) / 3))
    return T, modes


# ------------------------------------------------------------------ the whole thing
@dataclass
class DielectricResult:
    eps_inf: Optional[np.ndarray]
    eps_ionic: Optional[np.ndarray]
    born: Optional[BornResult]
    modes: List[dict]
    n_occ: int
    gap: float
    meta: dict = field(default_factory=dict)

    @property
    def eps_0(self):
        if self.eps_inf is None or self.eps_ionic is None:
            return None
        return np.asarray(self.eps_inf) + np.asarray(self.eps_ionic)

    @staticmethod
    def _avg(t):
        return None if t is None else float(np.trace(t)) / 3

    def principal(self, which="eps_0"):
        t = getattr(self, which)
        return None if t is None else np.linalg.eigvalsh(0.5 * (np.asarray(t) + np.asarray(t).T)).tolist()

    def summary(self) -> str:
        f = lambda t: "—" if t is None else f"{self._avg(t):.3f}  (principal {np.round(self.principal_of(t), 3).tolist()})"  # noqa: E731
        lines = [f"{self.n_occ} occupied states, gap {self.gap:.3f} eV",
                 f"eps_inf   {f(self.eps_inf)}" + (f"  [{self.meta.get('eps_inf_source')}]" if self.meta.get("eps_inf_source") else ""),
                 f"eps_ionic {f(self.eps_ionic)}", f"eps_0     {f(self.eps_0)}"]
        if self.born is not None:
            lines.append(self.born.summary())
        if self.meta.get("scph"):
            sc = self.meta["scph"]
            lines.append(f"SCPH at {sc['temperature']:g} K: " + "; ".join(
                f"{m['harmonic_cm']:.1f} -> {m['scph_cm'] if m['scph_cm'] is not None else 'n/a'}" for m in sc["modes"]))
        return "\n".join(lines)

    @staticmethod
    def principal_of(t):
        return np.linalg.eigvalsh(0.5 * (np.asarray(t) + np.asarray(t).T))

    def as_dict(self):
        cv = lambda t: None if t is None else np.asarray(t).tolist()   # noqa: E731
        return dict(eps_inf=cv(self.eps_inf), eps_ionic=cv(self.eps_ionic), eps_0=cv(self.eps_0),
                    eps_inf_avg=self._avg(self.eps_inf), eps_ionic_avg=self._avg(self.eps_ionic),
                    eps_0_avg=self._avg(self.eps_0), born=None if self.born is None else self.born.as_dict(),
                    modes=self.modes, n_occ=self.n_occ, gap=self.gap, meta=self.meta)

    def save(self, path, **kw):
        from .results import save_result
        return save_result(path, "dielectric", json.loads(json.dumps(self.as_dict(), default=float)), **kw)


def static(structure, hamiltonian=None, phonons=None, nk: int = 12, deltas=(0.01, 0.02), n_occ: Optional[int] = None,
           eps_inf_override=None, compute_eps_inf: bool = True, soft: str = "stop", threshold_cm: float = 20.0,
           born_only: bool = False, N: int = 24, Nperp: int = 4, dry_run: bool = False, log=None) -> DielectricResult:
    """eps_0 = eps_inf + eps_ionic for an insulator, at the geometry of ``structure`` (use the phonon geometry:
    ``phonons.structure()`` when the phonons come from a relaxation).

    phonons : :class:`tailwater.phonons.GammaPhonons` (from ``gamma_phonons`` / ``from_phonopy`` / ``scph``); None
        gives eps_inf (and Born charges) only.
    eps_inf_override : a number or 3x3 used instead of the model's eps_inf (e.g. experiment / DFPT; the model's is
        known to be low for closed-shell-cation oxides such as MgO or Al2O3).

    born_only : just the Born charges. ``dry_run`` returns the API-call cost."""
    from .api import resolve_hamiltonian_source
    from .structure import to_pymatgen
    log = log or (lambda *_: None)
    src = resolve_hamiltonian_source(hamiltonian)
    st = to_pymatgen(structure)
    if dry_run:
        c = born_charges(st, src, deltas=deltas, dry_run=True) if (phonons is not None or born_only) else src.cost([st])
        return c
    base = src(st)
    n_occ = int(n_occ) if n_occ else _filling(base)
    vbm, cbm, mu = band_edges(base, n_occ)
    gap = cbm - vbm
    log(f"{n_occ} occupied states, VBM {vbm:+.3f}, CBM {cbm:+.3f}, gap {gap:.3f} eV")
    if gap < 0.1:
        raise ValueError(f"No gap at this filling ({gap:.3f} eV): the static dielectric constant is defined for "
                         "insulators and semiconductors only.")
    meta = dict(vbm=vbm, cbm=cbm, mu=mu, nk=nk, deltas=list(map(float, np.atleast_1d(deltas))))
    if phonons is not None:
        meta.update(phonons=phonons.meta)
        if phonons.meta.get("scph"):
            meta["scph"] = phonons.meta["scph"]
    e_inf = None
    if not born_only:
        if eps_inf_override is not None:
            v = np.asarray(eps_inf_override, float)
            e_inf = v * np.eye(3) if v.ndim == 0 else v
            meta["eps_inf_source"] = "override"
        elif compute_eps_inf:
            e_inf = eps_inf(base, mu=mu, nk=nk)
            meta["eps_inf_source"] = "Tailwater H(R), Kubo interband"
    born = None
    T, modes = None, []
    if born_only or phonons is not None:
        born = born_charges(st, src, n_occ=n_occ, deltas=deltas, N=N, Nperp=Nperp, base_hr=base, log=log)
        if phonons is not None and not born_only:
            if len(phonons.masses) != len(st):
                raise ValueError("phonons and structure have different atom counts")
            T, modes = eps_ionic(born.Z, phonons, soft=soft, threshold_cm=threshold_cm)
    return DielectricResult(e_inf, T, born, modes, n_occ, gap, meta)
