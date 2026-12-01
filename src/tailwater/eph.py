"""Electron-phonon coupling from finite-difference Tailwater Hamiltonians and MLIP phonons (the Phonons & e-ph tab,
finite-difference route): alpha2F, alpha_tr2F, lambda, omega_log, Allen-Dynes Tc for several mu*, and rho(T).

    client = tailwater.Client(hop_threshold=-1.0)                 # UNCUT H(R): required
    ph = phonon_grids(atoms, calc, supercell=(5, 5, 5))           # q4/q8/q12/q16 phonon grids (any ASE calculator)
    run(atoms, client, ph, dry_run=True)                          # {"total": 1 + 6 * n_atoms + 1, "new": ...}
    r = run(atoms, client, ph)                                    # EphResult
    r.summary(); r.plot_a2f(); r.rho(t_max=600)

The displacement derivative dH/du is a central finite difference of Hamiltonians predicted for displaced N^3
supercells (``1 + 6 * n_atoms`` supercells plus the primitive cell, all from ``hamiltonian``). The server's default
``|H|`` cutoff (0.01 eV) removes most of the coupling, so ``run`` refuses cut Hamiltonians (validated on Al:
lambda 0.64 -> 0.42) unless ``check_uncut=False``. The autograd / EPW route needs the model itself and is not part
of the package.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import eph_fd as EF

__all__ = ["default_settings", "phonon_grids", "plan", "run", "EphResult", "is_uncut", "neutral_electrons"]

THZ_TO_EV = 4.135667696e-3
default_settings = EF.default_settings


def neutral_electrons(structure) -> Optional[float]:
    """Valence electrons of the neutral cell from the pseudopotential table (``tailwater.neutrality.ZVAL``)."""
    from .neutrality import ZVAL
    from .structure import to_pymatgen
    try:
        return float(sum(ZVAL[s.specie.symbol] for s in to_pymatgen(structure)))
    except KeyError:
        return None


def is_uncut(hr) -> bool:
    """True when the Hamiltonian carries elements below the served 0.01 eV cutoff (i.e. it was computed uncut)."""
    v = np.abs(np.asarray(hr.vals))
    return bool(len(v) and v.min() < 0.009)


def phonon_grids(atoms, calc, supercell=None, disp: float = 0.01, grids=(4, 8, 12, 16), progress=None) -> dict:
    """Force constants with an ASE calculator (phonopy, +-disp) and modes on full q-grids, in the arrays the e-ph
    integration reads (cell_A, tau, masses_amu, q<n>, w<n>_eV, ev<n>, force constants, metadata).
    ``supercell`` defaults to ~20 Angstrom per axis."""
    import phonopy
    from .phonons import force_constants
    from .structure import to_ase
    at = to_ase(atoms)
    cell = np.asarray(at.cell)
    tau = at.get_scaled_positions(wrap=True)
    sc = list(supercell) if supercell is not None else EF.default_settings(len(at), at.cell.lengths())["phonon_supercell"]
    t0 = time.time()
    ph = force_constants(at, calc, supercell=sc, disp=disp, progress=progress)
    arr = dict(cell_A=cell, tau=tau, symbols=np.array(at.get_chemical_symbols()),
               masses_amu=np.asarray(ph.primitive.masses, float), force_constants_eV_A2=ph.force_constants,
               supercell=np.array(sc), displacement_A=disp)
    for nq in grids:
        q = np.indices((nq,) * 3).reshape(3, -1).T / nq
        ph.run_qpoints(q, with_eigenvectors=True)
        d = ph.get_qpoints_dict()
        arr[f"q{nq}"] = q
        arr[f"w{nq}_eV"] = d["frequencies"] * THZ_TO_EV
        arr[f"ev{nq}"] = d["eigenvectors"]
    arr["metadata_json"] = json.dumps(dict(phonopy=phonopy.__version__, calculator=type(calc).__name__,
                                           displacement_A=disp, supercell=sc, seconds=round(time.time() - t0, 1)))
    return arr


def plan(structure, N: Optional[int] = None, h: Optional[float] = None) -> dict:
    """The structures a run needs: the primitive cell and the base + displaced N^3 supercells (``plan["structures"]``,
    ``plan["labels"]``) plus the mapping arrays ``assemble_vertex`` uses."""
    from pymatgen.core import Structure
    from .structure import to_pymatgen
    st = to_pymatgen(structure)
    d = EF.default_settings(len(st), st.lattice.abc)
    N = int(N or d["n_el"])
    h = float(h or d["fd_step"])
    lat = np.asarray(st.lattice.matrix)
    frac = np.asarray(st.frac_coords) % 1.0
    syms = [s.specie.symbol for s in st]
    p = EF.supercell_plan(lat, frac, syms, N, h)
    p["labels"] = ["primitive"] + [j["label"] for j in p["jobs"]]
    p["structures"] = [Structure(lat, syms, frac)] + [Structure(p["lattice"], p["species"], j["frac"])
                                                      for j in p["jobs"]]
    return p


def _hdict(hr):
    return dict(num_wann=hr.num_wann, on_site=hr.on_site, rows=hr.rows, cols=hr.cols, Rs=hr.Rs, vals=hr.vals,
                cell=hr.cell, positions=hr.positions)


@dataclass
class EphResult:
    summary_dict: dict
    out_dir: Optional[str] = None

    @property
    def spectra(self):
        return self.summary_dict["spectra"]

    def per_sigma(self, i=0):
        return self.spectra["per_sigma"][i]

    @property
    def lambda_ep(self):
        return self.per_sigma(0)["lambda_ep"]

    @property
    def lambda_tr(self):
        return self.per_sigma(0)["lambda_tr"]

    @property
    def omega_log_meV(self):
        return self.per_sigma(0)["omega_log_meV"]

    def tc(self, mu_star=0.13, sigma_index=0):
        for t in self.per_sigma(sigma_index)["Tc_estimates"]:
            if abs(t["mu_star"] - mu_star) < 1e-9:
                return t.get("Tc_K")
        return None

    def summary(self) -> str:
        lines = ["lambda per sigma: " + ", ".join(f"{p['sigma_eV']:.3f} eV -> {p['lambda_ep']:.4f}"
                                                  for p in self.spectra["per_sigma"])]
        p = self.per_sigma(0)
        lines.append(f"lambda_tr {p['lambda_tr']:.4f}, omega_log {p['omega_log_meV']:.2f} meV, "
                     f"rho(300 K) {p.get('rho_300K_uohm_cm', float('nan')):.3f} uOhm cm")
        lines.append("Tc (Allen-Dynes): " + ", ".join(
            f"mu*={t['mu_star']:.2f}: {t['Tc_K']:.2f} K" if t.get("Tc_K") is not None else f"mu*={t['mu_star']:.2f}: n/a"
            for t in p["Tc_estimates"]))
        failed = [g["name"] for g in self.summary_dict.get("gates", []) if not g.get("passed", True)]
        if failed:
            lines.append("FAILED checks: " + ", ".join(failed))
        return "\n".join(lines)

    def plot_a2f(self, ax=None, sigma_index=0):
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3.5))
        e = np.asarray(self.spectra["energy_meV"])
        p = self.per_sigma(sigma_index)
        ax.plot(e, p["alpha2F"], label="α²F")
        ax.plot(e, p["alpha2F_tr"], label="α²F_tr", ls="--")
        ax2 = ax.twinx()
        ax2.plot(e, p["cum_lambda"], color="k", lw=0.8, label="λ(ω)")
        ax.set_xlabel("ω (meV)")
        ax.legend(fontsize=8)
        return ax

    def rho(self, t_min=0.0, t_max=500.0, t_step=10.0, rho0=0.0):
        """Re-evaluate rho(T) on a new grid from the saved modes (needs ``out_dir``)."""
        if not self.out_dir:
            raise ValueError("This result has no saved run folder (pass out_dir to run).")
        res = EF.recompute_rho(self.out_dir, self.summary_dict, t_min, t_max, t_step, rho0)
        return res

    def as_dict(self):
        return self.summary_dict

    def save(self, path, **kw):
        from .results import save_result
        return save_result(path, "eph_fd", self.summary_dict, **kw)


def run(structure, hamiltonian=None, phonons=None, N: Optional[int] = None, h: Optional[float] = None,
        nk: Optional[int] = None, nq: Optional[int] = None, mu_mode: str = "zero", mu_star=(0.10, 0.13, 0.15),
        bin_meV: float = 0.25, T_range=(0.0, 500.0, 10.0), rho0: float = 0.0, workers: Optional[int] = None,
        out_dir: Optional[str] = None, check_uncut: bool = True, dry_run: bool = False, max_workers: int = 4,
        k_budget_mib: int = 512, log=None) -> EphResult:
    """Finite-difference e-ph for a metal.

    phonons : the dict from :func:`phonon_grids` (or a path to a saved ``phonons_fd.npz``), for the SAME cell.
    mu_mode : "zero" (the model's E_F) or "neutral" (electron count of the neutral cell from the valence table).
    nk must be a multiple of nq. ``dry_run`` returns the API-call cost of the plan."""
    from .api import resolve_hamiltonian_source
    log = log or (lambda *_: None)
    src = resolve_hamiltonian_source(hamiltonian)
    p = plan(structure, N, h)
    if dry_run:
        c = src.cost(p["structures"])
        c.update(supercell_atoms=len(p["species"]), N=p["N"], h=p["h"])
        return c
    if phonons is None:
        raise ValueError("Give phonons= (tailwater.eph.phonon_grids(...)).")
    ph = dict(np.load(phonons, allow_pickle=False)) if isinstance(phonons, (str, os.PathLike)) else dict(phonons)
    d = EF.default_settings(len(p["tau"]), np.linalg.norm(p["prim_lattice"], axis=1))
    nk = int(nk or d["nk"])
    nq = int(nq or d["nq"])
    if nk % nq:
        raise ValueError(f"The k mesh ({nk}) must be a multiple of the q mesh ({nq}).")
    if f"w{nq}_eV" not in ph:
        raise ValueError(f"The phonon dict has no q{nq} grid.")
    if not (np.allclose(ph["cell_A"], p["prim_lattice"], atol=1e-6) and np.allclose(ph["tau"], p["tau"], atol=1e-6)):
        raise ValueError("The phonons were computed for a different cell; recompute them for this structure.")
    ne = neutral_electrons(structure)
    if mu_mode == "neutral" and ne is None:
        raise ValueError("No valence-electron count for an element of this structure; use mu_mode='zero'.")
    EF.t_grid(*T_range)
    log(f"{len(p['structures'])} Hamiltonians ({src.cost(p['structures'])['new']} new), supercell {p['N']}^3 = "
        f"{len(p['species'])} atoms, step {p['h']} A")
    hrs = src.many(p["structures"], max_workers=max_workers)
    if check_uncut:
        cut = [lab for lab, hr in zip(p["labels"], hrs) if not is_uncut(hr)]
        if cut:
            raise RuntimeError("The Hamiltonian source returned CUT Hamiltonians (|H| <= 0.01 eV removed) for "
                               f"{cut[:3]}...: finite-difference e-ph needs the uncut H(R) (Client(hop_threshold=-1.0) "
                               "once the server supports it). Pass check_uncut=False to run anyway.")
    hd = {lab: _hdict(hr) for lab, hr in zip(p["labels"], hrs)}
    prim = hd.pop("primitive")
    v, gates = EF.assemble_vertex(p, hd, prim, log=log)
    del hd
    w = ph[f"w{nq}_eV"]
    if (w < -EF.CUTOFF).sum():
        raise RuntimeError(f"Unstable phonons on the q{nq} grid (lowest {w.min() * 1000:.2f} meV): lambda is undefined.")
    workers = max(1, int(workers or EF.default_workers()))
    resp, g2 = EF.integrate(v, np.asarray(p["prim_lattice"]), float(ne or 0.0), nk, nq, workers=workers,
                            mu_mode=mu_mode, log=log, progress=None, k_budget_mib=int(k_budget_mib))
    gates += g2
    obs = EF.observables(resp, ph, T=EF.t_grid(*T_range))
    gates.append(dict(name="spectral_weight", passed=obs["min_spectral_weight"] > -1e-9,
                      value=obs["min_spectral_weight"], detail="min A, A_tr must be >= -1e-9 eV"))
    if "w16_eV" in ph:
        w16 = ph["w16_eV"] * 1000
        gates.append(dict(name="phonon_stability", passed=bool(w16.min() >= -0.01), value=float(w16.min()),
                          detail=f"lowest q16 phonon {w16.min():.3f} meV (must be >= -0.01 meV)"))
    sp = EF.spectra(obs, resp, mu_stars=list(mu_star), bin_meV=float(bin_meV))
    sp["rho0_uohm_cm"] = float(rho0)
    summary = dict(settings=dict(N=p["N"], fd_step_A=p["h"], nk=resp["nk"], nq=nq, k_shift=resp["k_shift"],
                                 sigma_eV=EF.SIGMAS.tolist(), mu_mode=mu_mode, neutral_electrons=float(ne or 0.0),
                                 T_min=float(sp["T_K"][0]), T_max=float(sp["T_K"][-1]), T_step=float(T_range[2]),
                                 rho0_uohm_cm=float(rho0)),
                   mu_eV=resp["mu_eV"], gates=gates, spectra=sp, caveats=EF.CAVEATS)
    summary = EF.to_json(summary)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(EF.SIGMAS):
            ps = sp["per_sigma"][i]
            e = np.asarray(sp["energy_meV"])
            np.savetxt(out / f"alpha2F_sigma{s:.3f}.tsv", np.c_[e, ps["alpha2F"], ps["alpha2F_tr"], ps["cum_lambda"]],
                       delimiter="\t", header="energy_meV\talpha2F\talpha2F_transport\tcumulative_lambda")
        EF.write_rho_tsv(out, np.asarray(sp["T_K"]), [ps["rho"] for ps in sp["per_sigma"]], float(rho0))
        np.savez_compressed(out / "observables_fd.npz", **{k: v for k, v in obs.items()}, sigma_eV=EF.SIGMAS)
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return EphResult(summary, str(out_dir) if out_dir else None)
