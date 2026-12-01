"""Phonons with any ASE calculator (phonopy finite displacements), phonopy imports, and single-mode
self-consistent phonons (SCPH) for soft polar modes — the phonon half of the Phonons & e-ph and Dielectric tabs.

    ph = gamma_phonons(atoms, calc, supercell=(3, 3, 4))          # GammaPhonons: freq, eigenvectors, masses
    ph = from_phonopy("phonopy_params.yaml")                      # DFT / DFPT force constants
    ph_T = scph(ph, calc, T=300)                                   # soft modes renormalised at 300 K
    phobj = force_constants(atoms, calc, supercell=(4, 4, 4))     # phonopy object for dispersion / DOS
    disp = dispersion(phobj, structure=atoms)

Frequencies in THz (``.freq_cm`` for cm^-1). An MLIP carries no macroscopic field, so Gamma frequencies are TO.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from .conventions import AMU_A2, EV_PER_AMU_A2, HBAR, KB, THZ_TO_CM, THZ_TO_MEV

__all__ = ["GammaPhonons", "gamma_phonons", "from_phonopy", "force_constants", "dispersion", "phonon_dos", "scph",
           "PhononDispersion"]


@dataclass
class GammaPhonons:
    """Gamma-point modes of a primitive cell (TO for an MLIP). ``eigvec[:, m]`` is mode m (3N, mass-weighted,
    phonopy convention)."""
    cell: np.ndarray
    frac: np.ndarray
    symbols: List[str]
    masses: np.ndarray
    freq_THz: np.ndarray
    eigvec: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def freq_cm(self):
        return np.asarray(self.freq_THz) * THZ_TO_CM

    @property
    def freq_meV(self):
        return np.asarray(self.freq_THz) * THZ_TO_MEV

    @property
    def acoustic(self) -> List[int]:
        """The 3 modes of smallest ``|f|`` (an imaginary optical mode sorts below them and is NOT acoustic)."""
        return sorted(np.argsort(np.abs(self.freq_THz))[:3].tolist())

    @property
    def imaginary_cm(self) -> List[float]:
        ac = set(self.acoustic)
        return [float(f) for i, f in enumerate(self.freq_cm) if i not in ac and f < 0]

    def structure(self):
        from ase import Atoms
        return Atoms(self.symbols, cell=self.cell, scaled_positions=self.frac, pbc=True)

    def save(self, path):
        np.savez_compressed(path, cell=self.cell, frac=self.frac, symbols=np.array(self.symbols), masses=self.masses,
                            freq_THz=self.freq_THz, eigvec=self.eigvec,
                            meta_json=np.array(json.dumps(self.meta, default=_jsonable)))
        return str(path)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
        return cls(z["cell"], z["frac"], [str(s) for s in z["symbols"]], z["masses"], z["freq_THz"], z["eigvec"], meta)

    def summary(self) -> str:
        f = self.freq_cm
        ac = self.acoustic
        opt = np.delete(f, ac)
        s = f"{len(f)} modes; acoustic {np.round(f[ac], 2).tolist()} cm^-1; " + (
            f"optical {opt.min():.1f} .. {opt.max():.1f}" if opt.size else "no optical modes (one atom per cell)")
        if self.imaginary_cm:
            s += f"; IMAGINARY {np.round(self.imaginary_cm, 1).tolist()}"
        if self.meta.get("scph"):
            s += f"; SCPH at {self.meta['scph']['temperature']:g} K"
        return s


def _jsonable(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return float(o) if isinstance(o, (np.floating, np.integer)) else str(o)


def _gamma(ph):
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    ph.run_qpoints([[0.0, 0.0, 0.0]], with_eigenvectors=True)
    d = ph.get_qpoints_dict()
    return np.asarray(d["frequencies"][0]), np.asarray(d["eigenvectors"][0])


def _supercell_matrix(supercell):
    sc = np.asarray(supercell)
    if sc.ndim == 0:
        return np.eye(3, dtype=int) * int(sc)
    if sc.ndim == 1:
        return np.diag(sc.astype(int))
    return sc.astype(int)


def force_constants(atoms, calc, supercell=(2, 2, 2), disp: float = 0.01, plusminus: bool = True,
                    progress=None):
    """phonopy object with force constants from finite displacements of the given (primitive) cell."""
    import phonopy
    from ase import Atoms
    from phonopy.structure.atoms import PhonopyAtoms
    from .structure import to_ase
    at = to_ase(atoms)
    # masses from ASE (phonopy's table lacks some elements, e.g. Po; ASE also carries custom / isotope masses)
    ph = phonopy.Phonopy(PhonopyAtoms(symbols=at.get_chemical_symbols(), cell=np.asarray(at.cell),
                                      scaled_positions=at.get_scaled_positions(wrap=True),
                                      masses=np.asarray(at.get_masses(), float)),
                         supercell_matrix=_supercell_matrix(supercell), primitive_matrix=np.eye(3))
    ph.generate_displacements(distance=float(disp), is_plusminus=plusminus)
    cells = ph.supercells_with_displacements
    forces = []
    for i, s in enumerate(cells):
        a = Atoms(symbols=s.symbols, cell=s.cell, scaled_positions=s.scaled_positions, pbc=True)
        a.calc = calc
        forces.append(a.get_forces())
        if progress:
            progress(i + 1, len(cells))
    ph.forces = np.array(forces)
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    ph.force_constants = ph.force_constants          # (re)builds the dynamical matrix after symmetrisation
    return ph


def gamma_phonons(atoms, calc, supercell=(2, 2, 2), disp: float = 0.01, relax: str = "none", fmax: float = 0.005,
                  steps: int = 400, progress=None) -> GammaPhonons:
    """Gamma modes with an ASE calculator, optionally after relaxing ("atoms" keeps the cell, "cell" relaxes it)."""
    from .mlip import relax as _relax
    from .structure import to_ase
    at = to_ase(atoms)
    meta = {}
    if relax != "none":
        at, info = _relax(at, calc, mode=relax, fmax=fmax, steps=steps)
        meta["relax"] = info
    ph = force_constants(at, calc, supercell=supercell, disp=disp, progress=progress)
    freq, ev = _gamma(ph)
    meta.update(supercell=np.diag(_supercell_matrix(supercell)).tolist(), displacement_A=float(disp),
                source="ASE calculator " + type(calc).__name__)
    return GammaPhonons(np.asarray(at.cell), at.get_scaled_positions(wrap=True), at.get_chemical_symbols(),
                        np.asarray(ph.primitive.masses), freq, ev, meta)


def from_phonopy(path) -> GammaPhonons:
    """Gamma modes from a phonopy.yaml / phonopy_disp.yaml / phonopy_params.yaml (FORCE_SETS or FORCE_CONSTANTS
    next to it), e.g. from DFT / DFPT."""
    import phonopy
    path = Path(path).expanduser()
    ph = phonopy.load(str(path), produce_fc=True, log_level=0)
    prim = ph.primitive
    freq, ev = _gamma(ph)
    return GammaPhonons(np.asarray(prim.cell), np.asarray(prim.scaled_positions), list(prim.symbols),
                        np.asarray(prim.masses), freq, ev,
                        dict(source=f"imported ({path.name})", supercell=np.diag(ph.supercell_matrix).tolist()))


@dataclass
class PhononDispersion:
    x: np.ndarray
    freq_THz: np.ndarray            # (nq, nbranch)
    ticks: list
    qpts: np.ndarray

    def plot(self, ax=None, unit="THz"):
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        f = self.freq_THz * {"THz": 1.0, "cm-1": THZ_TO_CM, "meV": THZ_TO_MEV}[unit]
        ax.plot(self.x, f, color="C0", lw=0.9)
        for x, _ in self.ticks:
            ax.axvline(x, color="0.7", lw=0.6)
        ax.set_xticks([t[0] for t in self.ticks])
        ax.set_xticklabels([t[1] for t in self.ticks])
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xlim(self.x[0], self.x[-1])
        ax.set_ylabel(f"frequency ({unit})")
        return ax


def dispersion(ph, structure=None, path="auto", density: float = 40.0) -> PhononDispersion:
    """Phonon dispersion of a phonopy object along the structure's high-symmetry path (input-cell frame)."""
    from .structure import kpath, kpath_points
    cell = np.asarray(ph.primitive.cell)
    nodes = kpath(structure if structure is not None else _ph_atoms(ph)) if path == "auto" else list(path)
    q, x, ticks, _ = kpath_points(nodes, cell, density)
    ph.run_qpoints(q)
    f = np.asarray(ph.get_qpoints_dict()["frequencies"])
    return PhononDispersion(x, f, ticks, q)


def _ph_atoms(ph):
    from ase import Atoms
    p = ph.primitive
    return Atoms(list(p.symbols), cell=np.asarray(p.cell), scaled_positions=np.asarray(p.scaled_positions), pbc=True)


def phonon_dos(ph, mesh=(16, 16, 16), sigma: Optional[float] = None):
    """(frequencies THz, DOS states/THz) on a q-mesh."""
    ph.run_mesh(list(mesh))
    ph.run_total_dos(sigma=sigma)
    d = ph.get_total_dos_dict()
    return np.asarray(d["frequency_points"]), np.asarray(d["total_dos"])


# ------------------------------------------------------------------ SCPH
def _q2(omega2, T):
    """<Q^2> (amu A^2) of a harmonic mode with omega^2 (eV/amu/A^2) at T (K): hbar/2W coth(hbar W / 2kT)."""
    W = np.sqrt(omega2 * EV_PER_AMU_A2)
    x = HBAR * W / (2 * KB * max(T, 1e-6))
    return HBAR / (2 * W) / np.tanh(x) / AMU_A2


def _sphere_dirs(d, rng):
    """Directions in a d-dim degenerate subspace whose average of any quartic form equals its angular average
    (a spherical 4-design): d=2 -> 4 angles 45 deg apart, d=3 -> the 6 icosahedral axes; else 40 random."""
    if d == 1:
        return np.ones((1, 1))
    if d == 2:
        t = np.deg2rad([0, 45, 90, 135])
        return np.stack([np.cos(t), np.sin(t)], 1)
    if d == 3:
        g = (1 + 5 ** 0.5) / 2
        v = np.array([[0, 1, g], [0, -1, g], [1, g, 0], [-1, g, 0], [g, 0, 1], [g, 0, -1]], float)
        return v / np.linalg.norm(v, axis=1)[:, None]
    v = rng.normal(size=(40, d))
    return v / np.linalg.norm(v, axis=1)[:, None]


def scph(phonons: GammaPhonons, calc, T: float = 300.0, below_cm: float = 250.0, umax: float = 0.30, npts: int = 12,
         emax: float = 0.25, log=None) -> GammaPhonons:
    """Single-mode self-consistent phonons for the soft optical Gamma modes (harmonic f < ``below_cm``).

    For each mode (or degenerate set, averaged over a spherical 4-design so the result does not depend on how the
    solver rotated degenerate eigenvectors) the calculator maps E(Q) along the mode on the unit cell and the even
    part is fitted as a Q^2/2 + b Q^4 up to ``emax`` eV. With the exact harmonic w0^2 and Gaussian averages:

        W^2 = w0^2 + 4 (d + 2) <b> <Q^2>(W),     <Q^2> = hbar / (2W) coth(hbar W / 2 k T)

    solved by bisection (unique root for <b> > 0). Cubic terms do not enter at this order (their relative size is
    reported); coupling between different modes is neglected. Returns a new GammaPhonons with the renormalised
    frequencies, ``meta["scph"]`` (per-mode records) and ``meta["harmonic_cm"]``."""
    from ase import Atoms
    log = log or (lambda *_: None)
    rng = np.random.default_rng(0)
    at = phonons.structure()
    freq_THz, ev = np.asarray(phonons.freq_THz, float), np.asarray(phonons.eigvec)
    m = np.asarray(at.get_masses())
    nat = len(at)
    pos0 = at.get_positions()
    a0 = Atoms(at.get_chemical_symbols(), cell=at.cell, positions=pos0, pbc=True)
    a0.calc = calc
    E0 = a0.get_potential_energy()
    f_cm = freq_THz * THZ_TO_CM
    acoustic = set(np.argsort(np.abs(freq_THz))[:3].tolist())
    new = freq_THz.copy()
    cand = [i for i in range(len(freq_THz)) if i not in acoustic and f_cm[i] < below_cm]
    groups = []
    for i in cand:                                   # degenerate sets (within 0.5 cm^-1)
        for gset in groups:
            if abs(f_cm[gset[0]] - f_cm[i]) < 0.5:
                gset.append(i)
                break
        else:
            groups.append([i])

    def bmap(e):
        e = e / np.linalg.norm(e)
        dq = e / np.sqrt(m)[:, None]
        qmax = umax / np.abs(dq).max()
        Q = np.linspace(qmax / npts, qmax, npts)
        Ep, Em = [], []
        for q in Q:
            for sgn, store in ((1, Ep), (-1, Em)):
                a = a0.copy()
                a.positions = pos0 + sgn * q * dq
                a.calc = calc
                store.append(a.get_potential_energy() - E0)
        Ep, Em = np.array(Ep), np.array(Em)
        Ev, Eo = (Ep + Em) / 2, (Ep - Em) / 2
        keep = Ev <= emax
        if keep.sum() < 4:
            keep = np.arange(len(Q)) < 4
        (ah, b), *_ = np.linalg.lstsq(np.stack([Q[keep] ** 2 / 2, Q[keep] ** 4], 1), Ev[keep], rcond=None)
        return b, ah, int(keep.sum()), float(np.abs(Eo).max() / max(np.abs(Ev).max(), 1e-12))

    out = []
    for gset in groups:
        d = len(gset)
        basis = []
        for i in gset:
            e = np.real(ev[:, i])
            if np.linalg.norm(e) < 1e-8:
                e = np.imag(ev[:, i])
            basis.append(e)
        B = np.linalg.qr(np.array(basis).T)[0]
        maps = [bmap((B @ n).reshape(nat, 3)) for n in _sphere_dirs(d, rng)]
        bavg = float(np.mean([x[0] for x in maps]))
        kappa = 4 * (d + 2) * bavg
        f0 = float(np.mean(freq_THz[gset]))
        w02 = np.sign(f0) * (2 * np.pi * f0 * 1e12) ** 2 / EV_PER_AMU_A2

        def g(W2):
            return W2 - w02 - kappa * _q2(W2, T)
        lo, hi = 1e-7, 10.0
        ok = kappa > 0 and g(lo) < 0 < g(hi)
        if ok:
            for _ in range(200):
                mid = np.sqrt(lo * hi)
                lo, hi = (mid, hi) if g(mid) < 0 else (lo, mid)
            W2 = np.sqrt(lo * hi)
        fc = float(np.mean([np.sign(x[1]) * np.sqrt(abs(x[1]) * EV_PER_AMU_A2) for x in maps])) / (2 * np.pi * 2.99792458e10)
        rec = dict(modes=gset, degeneracy=d, harmonic_cm=round(f0 * THZ_TO_CM, 2), fit_curvature_cm=round(fc, 2),
                   quartic_avg=round(bavg, 6), quartic_spread=round(float(np.ptp([x[0] for x in maps])), 6),
                   n_directions=len(maps), n_energies=len(maps) * 2 * npts + 1, odd_rel=round(max(x[3] for x in maps), 4))
        if ok:
            W = np.sqrt(W2 * EV_PER_AMU_A2)
            new[gset] = W / (2 * np.pi) / 1e12
            rec.update(scph_cm=round(float(W / (2 * np.pi) / 1e12 * THZ_TO_CM), 2),
                       rms_Q=round(float(np.sqrt(_q2(W2, T))), 4))
            log(f"SCPH {d}-fold mode {f0 * THZ_TO_CM:7.1f} -> {rec['scph_cm']:7.1f} cm^-1 (quartic {bavg:+.4f})")
        else:
            rec.update(scph_cm=None)
            log(f"SCPH mode {f0 * THZ_TO_CM:7.1f}: no self-consistent solution at {T:g} K; kept harmonic")
        out.append(rec)
    meta = dict(phonons.meta, scph=dict(temperature=float(T), below_cm=float(below_cm), modes=out),
                harmonic_cm=np.round(f_cm, 2).tolist())
    return GammaPhonons(phonons.cell, phonons.frac, phonons.symbols, phonons.masses, new, ev, meta)
