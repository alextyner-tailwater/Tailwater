"""Static Hubbard U (Dudarev / FLL) on the d shells of a Tailwater Hamiltonian — the Hubbard U + V tab (U alone;
``V=`` hands over to :mod:`tailwater.hubbard_uv`).

    r = run(hr, structure=atoms, U={"Ni": 6.0}, seed="ferro")
    r.summary(); r.hr          # corrected SparseHR (None if not converged)

Fixed-H0 mean-field postprocessing (not charge-self-consistent DFT+U): E_U = sum_I Ueff_I/2 Tr[n_I - n_I^2],
V_I = Ueff_I (1/2 - n_I) on the full ten-state d shell of each correlated site (spinor slots 8..17), every spinor
eigenstate holding one electron. The converged on-site potential is added to H(R) as a new Hamiltonian.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import _hubbard_core as HC
from .hr import as_hr, basis_of, default_electrons

__all__ = ["run", "HubbardResult", "d_elements", "HubbardSCF", "subspaces_from_basis", "add_onsite_potential",
           "spin_moments"]

HubbardSCF = HC.HubbardSCF
subspaces_from_basis = HC.subspaces_from_basis
add_onsite_potential = HC.add_onsite_potential
spin_moments = HC.spin_moments


def d_elements(hr, structure=None) -> List[str]:
    """Elements whose atoms carry a full d shell (slots 8..17) in this Hamiltonian's basis."""
    basis = basis_of(hr, structure)
    return sorted({b["element"] for b in basis if all(s in b["slots"] for s in range(8, 18))})


@dataclass
class HubbardResult:
    converged: bool
    hr: Optional[object]                 # corrected SparseHR, or None
    summary_dict: dict
    potentials: list = field(default_factory=list)
    densities: list = field(default_factory=list)
    onsite_correction: Optional[np.ndarray] = None

    def summary(self) -> str:
        s = self.summary_dict
        lines = [f"{'converged' if s['converged'] else 'NOT converged'} after {s['iterations']} iterations "
                 f"(residual {s['residual_eV']:.2e} eV); U_eff {s['u_eff_eV']}",
                 f"gap {s['baseline']['gap_eV']} -> {s['corrected']['gap_eV']} eV on the {s['mesh']}-mesh"]
        for site in s["sites"]:
            lines.append(f"  {site['label']}: d population {site['d_population']:.3f}, moment {site['moment_muB']}")
        return "\n".join(lines)

    def as_dict(self):
        return self.summary_dict

    def save(self, path, **kw):
        from .results import save_result
        return save_result(path, "hubbard", json.loads(json.dumps(self.summary_dict, default=float)), **kw)


def run(hr, structure=None, U: Optional[Dict[str, float]] = None, n_electrons: Optional[int] = None, mesh: int = 6,
        kT: float = 0.02, seed: str = "none", seed_eV: float = 0.2, maxiter: int = 200, tol: float = 1e-5,
        mixing: float = 0.3, vacuum_axes=(), initial_potentials=None, folder=None, log=None, V=None,
        solver: str = "auto", initial=None):
    """Self-consistent static U on every atom of the elements in ``U`` (eV, U_eff > 0, d shells only).

    seed : "none" (start paramagnetic) or "ferro" (break spin symmetry with a ``seed_eV`` exchange kick on the
        correlated sites). ``n_electrons`` defaults to the states below the model's zero. ``initial_potentials``
        restarts from a previous run's ``potentials``.
    V : inter-site V, e.g. ``[{"pair": "Mn-O", "V": 2.5, "cutoff": 2.5}]`` (eV, Å). When given, the U + V solver of
        :mod:`tailwater.hubbard_uv` runs instead (needs ``structure``) and a ``HubbardUVResult`` is returned.
    solver : "auto" (default) runs the Anderson-mixing SCF and, if it does not converge within ``maxiter``, the
        variational solver of :mod:`tailwater.hubbard_uv` (L-BFGS on the same functional; the desktop app's
        default), whose ``HubbardUVResult`` is then returned. "mixing" never falls back; "variational" skips the
        mixing SCF.
    initial : restart the variational / U + V solver from a previous run's state
        (``HubbardUVResult.state``, i.e. ``(p, t)``)."""
    if solver not in ("auto", "mixing", "variational"):
        raise ValueError(f"solver must be 'auto', 'mixing' or 'variational', got {solver!r}")
    if solver == "variational" and not V:
        from . import hubbard_uv
        return hubbard_uv.run(hr, structure, U=U, V=None, n_electrons=n_electrons, mesh=mesh, kT=kT, seed=seed,
                              seed_eV=seed_eV, maxiter=max(int(maxiter), 240), tol=tol, vacuum_axes=vacuum_axes,
                              folder=folder, log=log, initial=initial)
    if V:
        from . import hubbard_uv
        return hubbard_uv.run(hr, structure, U=U, V=V, n_electrons=n_electrons, mesh=mesh, kT=kT, seed=seed,
                              seed_eV=seed_eV, maxiter=max(int(maxiter), 240), tol=tol, vacuum_axes=vacuum_axes,
                              folder=folder, log=log, initial=initial)
    from .conventions import kmesh
    log = log or (lambda *_: None)
    hr = as_hr(hr)
    u = {k: float(v) for k, v in (U or {}).items() if v not in (None, "") and float(v) > 0}
    if not u:
        raise ValueError("Give U_eff > 0 for at least one element with a d shell, e.g. U={'Ni': 6.0}.")
    basis = basis_of(hr, structure, folder)
    missing = [e for e in u if not any(b["element"] == e and all(s in b["slots"] for s in range(8, 18)) for b in basis)]
    if missing:
        raise ValueError(f"No full d shell in the basis for {missing}.")
    signs = [(1.0 if seed == "ferro" else 0.0) if b["element"] in u else 0.0 for b in basis]
    blocks = subspaces_from_basis(basis, u, None, signs)
    ne = int(n_electrons) if n_electrons else default_electrons(hr, mesh=4, vacuum_axes=vacuum_axes)
    ks = kmesh(mesh, vacuum_axes)
    log(f"Static U on {len(blocks)} site(s); {len(ks)} k-points, {ne} electrons, kT {kT} eV")
    h0 = np.array([hr.Hk(k).toarray() for k in ks])
    scf = HubbardSCF(h0, blocks, ne, kT=float(kT))
    zero = [np.zeros((len(b.indices),) * 2, complex) for b in blocks]
    base_rho, base_e, _ = scf.density(zero)
    r = scf.solve(maxiter=int(maxiter), tol=float(tol), mixing=float(mixing), seed_eV=float(seed_eV),
                     initial_potentials=initial_potentials)
    pots = list(r["potentials"])
    v = scf.embed(pots)
    mom = spin_moments(list(r["densities"]))

    def edges(e):
        e = np.asarray(e)
        sep = float(e[:, ne].min() - e[:, ne - 1].max()) if ne < e.shape[1] else float("nan")
        return dict(gap_eV=round(max(0.0, sep), 4), signed_separation_eV=round(sep, 4))
    summary = dict(converged=bool(r["converged"]), u_eff_eV=u, nelectrons=ne, mesh=int(mesh),
                   iterations=len(r.get("history", [])) or None,
                   residual_eV=float(r.get("residual_potential_eV", float("nan"))),
                   baseline=edges(base_e), corrected=edges(r["eigenvalues"]),
                   sites=[dict(label=b.label, d_population=round(float(np.trace(x).real), 4),
                               moment_muB=[round(float(m), 3) for m in mm])
                          for b, x, mm in zip(blocks, r["densities"], mom)],
                   baseline_moments=[[round(float(m), 3) for m in mm] for mm in spin_moments(base_rho)],
                   note="Fixed-H0 static U (Dudarev/FLL) on full d shells; not charge self-consistent.")
    if not r["converged"] and solver == "auto":
        log(f"Mixing SCF not converged after {maxiter} iterations (residual "
            f"{summary['residual_eV']:.2e} eV); switching to the variational solver")
        from . import hubbard_uv
        return hubbard_uv.run(hr, structure, U=U, V=None, n_electrons=n_electrons, mesh=mesh, kT=kT, seed=seed,
                              seed_eV=seed_eV, maxiter=max(int(maxiter), 240), tol=tol, vacuum_axes=vacuum_axes,
                              folder=folder, log=log, initial=initial)
    corrected = None
    if r["converged"]:
        corrected = add_onsite_potential(hr, v)
        corrected.basis = hr.basis
        corrected.meta = dict(hr.meta, hubbard=dict(u_eff_eV=u, mesh=int(mesh)))
    return HubbardResult(bool(r["converged"]), corrected, summary, pots, list(r["densities"]), v)
