"""One call for the long-range physics a local Tailwater Hamiltonian leaves out.

A Tailwater H(R) is built from atomic environments a few angstrom wide. Two kinds of long-range
electrostatics are therefore missing from it, and :func:`long_range` restores whichever a
structure needs:

1. **Band alignment across interfaces.** The model places every layer near its own energy zero,
   so band offsets come out compressed. When a structure contains two or more materials, the
   screened charge-neutrality lineup (:class:`tailwater.lineup.ZeroFieldLineup`,
   ``steps="neutrality"``) flattens each layer and sets the interface steps.
2. **Polarization fields.** A polar layer (wurtzite along c, a polar surface, a polar interface)
   carries bound charges whose field the model cannot see. For planar geometries (slabs,
   superlattices, stacks), :mod:`tailwater.polar` reads the bound sheets from the model's own
   charges, solves Poisson along the stacking normal and lets the model's electrons respond
   self-consistently — including the compensation (metallised polar surfaces, 2D carrier gases)
   when the field would otherwise close the gap.

.. code-block:: python

    from tailwater import long_range

    res = long_range(hr, atoms)          # decides what is needed
    res.hr                               # corrected SparseHR: bands, DOS, LDOS, NEGF
    print(res.summary())                 # what was applied, and why
    res.plot_map()                       # LDOS along the stacking axis

Nothing external enters: no DFT offsets, no dielectric constants, no bulk references.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import polar as PL


def _device(device):
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "numpy"
    except ImportError:
        return "numpy"


def _as_atoms(atoms):
    if hasattr(atoms, "sites") and not hasattr(atoms, "get_positions"):          # pymatgen Structure
        from pymatgen.io.ase import AseAtomsAdaptor
        return AseAtomsAdaptor.get_atoms(atoms)
    return atoms


def classify_geometry(atoms, vacuum_min: float = 5.0) -> dict:
    """Vacuum-padded lattice directions -> 'bulk' (none), 'slab' (one), 'wire' (two), 'particle' (three)."""
    vac = []
    for ax in range(3):
        nrm, A, L = PL.stacking_frame(atoms.cell, ax)
        s = atoms.positions @ nrm
        if PL.vacuum_gaps(s, L, vacuum_min):
            vac.append(ax)
    kind = {0: "bulk", 1: "slab", 2: "wire", 3: "particle"}[len(vac)]
    return dict(kind=kind, vacuum_axes=vac)


def _polar_kmesh(nk, nw, budget):
    """The lineup's Gamma-centred mesh, thinned until (k-points) x (orbitals/1000)^3 <= budget: the field is
    macroscopic, and each self-consistent pass costs one diagonalisation per k-point."""
    nk = [int(x) for x in nk]
    while np.prod(nk) * (nw / 1000.0) ** 3 > budget and max(nk) > 1:
        nk[int(np.argmax(nk))] -= 1
    grids = [(np.arange(n) - n // 2) / n for n in nk]
    return tuple(nk), np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, 3)


def _planar_axis(atoms, groups, geom, vacuum_min, axis):
    """Stacking axis along which ``groups`` are layered (slab: its vacuum axis); None if not planar."""
    cands = [axis] if axis != "auto" else (geom["vacuum_axes"] if geom["kind"] == "slab" else [2, 0, 1])
    for ax in cands:
        cell = np.asarray(atoms.cell, float)
        i, j = [x for x in (0, 1, 2) if x != ax]
        nrm, A, L = PL.stacking_frame(cell, ax)
        if abs(cell[i] @ nrm) > 1e-6 or abs(cell[j] @ nrm) > 1e-6:
            continue
        try:
            regs = PL.planar_regions(np.mod(atoms.positions @ nrm, L), L, groups, vacuum_min)
        except ValueError:
            continue
        if len(regs) >= 2:
            return ax, regs
    return None, None


@dataclass
class LongRangeResult:
    """Outcome of :func:`long_range`."""
    hr: object
    atoms: object
    geometry: dict
    applied: List[str]
    lineup: Optional[object] = None             # tailwater.lineup.LineupResult
    polar: Optional[object] = None              # tailwater.polar.PolarResult
    flags: list = field(default_factory=list)
    options: dict = field(default_factory=dict)
    elapsed: float = 0.0

    # ---- summaries ----
    def report(self) -> dict:
        out = dict(geometry=self.geometry, applied=self.applied, flags=self.flags, elapsed_s=round(self.elapsed, 1),
                   options={k: v for k, v in self.options.items() if isinstance(v, (str, int, float, bool, type(None)))})
        if self.lineup is not None:
            out["alignment"] = self.lineup.report()
        if self.polar is not None:
            out["polar"] = self.polar.report()
        return out

    def summary(self) -> str:
        g = self.geometry
        lines = [f"long_range: {g['kind']} ({g.get('n_domains', 1)} material domain(s)"
                 + (f", stacking axis a{g['axis'] + 1}" if g.get("axis") is not None else "") + ")"]
        lines.append("  applied: " + (", ".join(self.applied) if self.applied else "nothing (no long-range correction needed)"))
        if self.lineup is not None:
            lu = self.lineup
            for d in lu.domains:
                if d.kind == "gapped":
                    lines.append(f"  {d.label:>12s}: aligned VBM {d.vbm:+.3f} eV"
                                 + (f", CBM {d.cbm:+.3f} eV" if np.isfinite(d.cbm) else ""))
            if any(f.get("flag") == "loop_closure" for f in lu.flags):
                # one flat-band alignment cannot satisfy every step: show them, since the offset is interface-specific
                for f in lu.interfaces:
                    if np.isfinite(f.step):
                        lines.append(f"  interface {lu.domains[f.a].label}|{lu.domains[f.b].label} ({f.n_bonds} bonds): "
                                     f"step {f.step:+.3f} eV, residual {f.residual:+.3f} eV")
        if self.polar is not None:
            p = self.polar
            for s in p.sheets:
                if s.significant and not p.applied:
                    why = ("  [not applied: the field did not converge]" if p.mode == "self_consistent"
                           else f"  [not applied: mode {p.mode}]")
                elif s.significant:
                    why = ""
                elif s.kind == "space_charge":
                    why = "  [space charge, not applied]"
                else:
                    why = "  [below noise, not applied]"
                lines.append(f"  sheet {s.left}|{s.right}: {s.sigma:+.4f} C/m^2 ({s.sigma_e:+.4f} e/cell){why}")
            if p.applied:
                lines.append(f"  field: {p.mode}, {'converged' if p.converged else 'NOT converged'} in {p.n_iter} it.; "
                             f"moved {p.moved_charge:.4f} e/cell")
                lines.append("  interior field (V/A, electron potential energy slope): "
                             + ", ".join(f"{k} {v:+.4f}" for k, v in p.interior_field.items()))
                lines.append("  drop across layers incl. interface zones (not robust when compensated): "
                             + ", ".join(f"{k} {v:+.2f} eV" for k, v in p.drop.items()))
        for f in self.flags:
            msg = f.get("note") or f.get("msg")                  # polar flags carry a note, alignment flags a msg
            lines.append(f"  flag: {f.get('flag')}" + (f" — {msg}" if msg else ""))
        return "\n".join(lines)

    def save(self, directory: str, figures: bool = True, hr: bool = True) -> str:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "long_range_report.json"), "w") as f:
            json.dump(self.report(), f, indent=1, default=float)
        if hr and hasattr(self.hr, "save"):
            self.hr.save(os.path.join(directory, "wannier90_hr_long_range.npz"))
        if figures and self.polar is not None:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
            self.plot_map(ax=ax[0])
            self.plot_profile(ax=ax[1])
            fig.tight_layout()
            fig.savefig(os.path.join(directory, "long_range.png"), dpi=140)
            plt.close(fig)
        return directory

    # ---- plots ----
    def _stack_coord(self):
        ax = self.geometry.get("axis")
        nrm, A, L = PL.stacking_frame(self.atoms.cell, 2 if ax is None else ax)
        return self.atoms.positions @ nrm, L

    def plot_profile(self, ax=None):
        """Added electron potential energy along the stacking axis (polar field), region boundaries dotted."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3.5))
        if self.polar is None:
            ax.text(0.5, 0.5, "no polar field applied", ha="center", transform=ax.transAxes)
            return ax
        p = self.polar
        ax.plot(p.zg, p.U, "k-", lw=1.3)
        for r in p.regions:
            ax.axvline(r.lo, color="0.6", ls=":", lw=0.8)
            ax.text(0.5 * (r.lo + r.hi), ax.get_ylim()[1], r.label, ha="center", va="bottom", fontsize=8)
        ax.set_xlabel("position along the stacking axis (A)")
        ax.set_ylabel("added potential energy (eV)")
        return ax

    def plot_map(self, ax=None, emin=-6.0, emax=6.0, sigma=0.08, cmap="magma"):
        """Local DOS of the corrected Hamiltonian along the stacking axis (energies vs the Fermi level)."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))
        if self.polar is not None and self.polar.spectrum is not None:
            Es, Ps = self.polar.spectrum
            mu = self.polar.mu
        elif self.lineup is not None:
            return self.lineup.plot_map(ax=ax)
        else:
            ax.text(0.5, 0.5, "nothing applied", ha="center", transform=ax.transAxes)
            return ax
        eg = np.linspace(emin, emax, 500)
        L_ = np.zeros((Ps.shape[2], len(eg)))
        for k in range(Es.shape[0]):
            g = np.exp(-0.5 * ((eg[None, :] - (Es[k] - mu)[:, None]) / sigma) ** 2)
            L_ += Ps[k].T @ g
        z, _ = self._stack_coord()
        o = np.argsort(z)
        img = L_[o].T
        ax.imshow(np.minimum(img, np.percentile(img, 99) * 0.3), aspect="auto", origin="lower",
                  extent=[z[o].min(), z[o].max(), emin, emax], cmap=cmap, interpolation="nearest")
        ax.axhline(0, color="c", ls="--", lw=1)
        ax.set_xlabel("position along the stacking axis (A)")
        ax.set_ylabel("E - E_F (eV)")
        return ax


def long_range(hr, atoms, labels=None, align="auto", polar="auto", steps="neutrality", reference="metal",
               axis="auto", vacuum_min: float = 5.0, kgrid=None, k_density: float = 36.0, device: str = "auto",
               zval: Optional[dict] = None, polar_sheets: str = "significant", space_charge: bool = False,
               lineup_opts: Optional[dict] = None, polar_opts: Optional[dict] = None,
               polar_kbudget: float = 1000.0, strict: bool = False, verbose: bool = True) -> LongRangeResult:
    """Apply the long-range corrections a Tailwater Hamiltonian needs.

    Parameters
    ----------
    hr, atoms : the model (SparseHR) and its structure (ASE Atoms or pymatgen Structure)
    labels : per-atom material labels (or the name of an ``atoms.arrays`` entry); default automatic
        domains. Give labels to separate layers of one chemistry (e.g. wurtzite / zincblende polytypes).
    align : "auto" (when >= 2 material domains), True, False
    polar : "auto" (planar geometry with a significant bound charge), True (planar, report and apply),
        False
    steps : interface steps for the alignment (see :class:`~tailwater.lineup.ZeroFieldLineup`);
        "neutrality" (default) needs no external input
    axis : stacking axis (lattice-vector index) or "auto"
    vacuum_min : atom-free width (A) that counts as vacuum
    polar_sheets : "significant" (default: bound charges above the scatter of their layer's
        period average — crystalline polarization jumps; the random dipole of an amorphous layer stays
        out) or "all"
    space_charge : also apply the field of charge the (aligned) zero-field model already puts across a
        layer's gap — a layer whose own bands cross the Fermi level (the lineup's
        ``fermi_level_outside_gap``) — i.e. band bending. Off by default: those sheets are reported,
        not applied, and the zero-field alignment is left as it is there.
    zval : valence charges per element, overriding the model's pseudopotential valences
    lineup_opts, polar_opts : passed to :class:`~tailwater.lineup.ZeroFieldLineup` and
        :func:`tailwater.polar.planar_field`
    polar_kbudget : cost cap of the polar k-mesh, (k-points) x (orbitals/1000)^3 (the lineup's mesh is thinned
        to fit; small cells keep it)
    strict : re-raise a failing stage instead of flagging it and returning what succeeded

    Returns
    -------
    LongRangeResult with ``hr`` (corrected model), ``lineup``, ``polar``, ``report()``, ``summary()``.
    """
    from .lineup import ZeroFieldLineup, orbital_atom_map
    t0 = time.time()
    atoms = _as_atoms(atoms)
    dev = _device(device)
    lo = dict(lineup_opts or {})
    po = dict(polar_opts or {})
    log = (lambda m: print(m, flush=True)) if verbose else (lambda m: None)
    flags, applied = [], []

    geom = classify_geometry(atoms, vacuum_min)
    lo.setdefault("zval", zval)
    lu = ZeroFieldLineup(hr, atoms, labels=labels, steps=steps, reference=reference, kgrid=kgrid,
                         k_density=k_density, device=dev, verbose=verbose, **lo)
    lu._detect_domains()
    groups = {d.label: d.atoms for d in lu.domains}
    geom["n_domains"] = len(groups)
    geom["domains"] = {d.label: d.formula for d in lu.domains}
    ax, regions = _planar_axis(atoms, groups, geom, vacuum_min, axis)
    geom["planar"] = ax is not None
    if ax is not None and geom["kind"] == "bulk" and len(groups) >= 2:
        geom["kind"] = "superlattice"
    if ax is not None:
        geom["axis"] = int(ax)
        redo = False
        if "min_interface_bonds" not in lo:
            # verified planar layers: every boundary plane between two layers is an interface, even one crossed
            # by a single bond per (small) in-plane cell ...
            lu.opts["min_interface_bonds"] = 1
            redo = True
        if lo.get("stack_axis") is None:
            # ... and one interface per plane: the contact patches of a weakly bonded, rough or incommensurate
            # boundary are merged instead of each becoming an interface of its own
            lu.opts["stack_axis"] = int(ax)
            redo = True
        if redo:
            lu._detect_domains()
    log(f"long_range: {geom['kind']}{' (planar, axis a%d)' % (ax + 1) if ax is not None else ''}, "
        f"{len(groups)} domain(s): {', '.join(groups)}")

    # ---- 1. band alignment ----
    lineup = None
    hr0 = hr
    do_align = (align is True) or (align == "auto" and len(groups) >= 2)
    if do_align and len(groups) >= 2:
        try:
            lineup = lu.run()
            hr0 = lineup.hr
            applied.append(f"alignment ({steps} steps)")
            flags.extend(dict(f, source="alignment") for f in lineup.flags)
        except Exception as exc:                                    # noqa: BLE001
            if strict:
                raise
            flags.append(dict(flag="alignment_failed", note=f"{type(exc).__name__}: {exc}"))
    elif do_align:
        flags.append(dict(flag="alignment_skipped", note="one material domain: nothing to align"))

    # ---- 2. polarization fields (planar geometries) ----
    pres = None
    if polar:
        if ax is None:
            if geom["kind"] != "bulk" or len(groups) > 1:
                flags.append(dict(flag="polar_skipped_geometry",
                                  note=f"polar fields are implemented for planar stacks; '{geom['kind']}' with "
                                       "non-layered domains is not handled (bound charges not evaluated)"))
        else:
            nk_p, kp = _polar_kmesh(lu._kmesh()[0], hr.num_wann, polar_kbudget)
            geom["polar_kmesh"] = list(nk_p)
            kinds = {d.label: d.kind for d in lineup.domains} if lineup is not None else {}
            for r in regions:
                r.kind = kinds.get(r.label, r.kind)
            if lineup is not None and lineup.neutrality is not None and "eps_estimate" not in po:
                ev = [v.get("eps") for v in lineup.neutrality["domains"].values() if v.get("eps") is not None]
                ev = [e for e in ev if np.isfinite(e)]
                if ev:
                    po["eps_estimate"] = float(np.median(ev))
            try:
                kw = dict(axis=ax, zval=zval, sheets=polar_sheets, device=dev, verbose=verbose,
                          atom_of_orb=orbital_atom_map(hr0, atoms), space_charge=space_charge)
                kw.update(po)                                   # polar_opts override the defaults
                pres = PL.planar_field(hr0, atoms, regions, kp, **kw)
            except Exception as exc:                                # noqa: BLE001
                if strict:
                    raise
                pres = None
                flags.append(dict(flag="polar_failed", note=f"{type(exc).__name__}: {exc}"))
        if pres is not None:
            flags.extend(dict(f, source="polar") for f in pres.flags)
            if pres.applied:
                applied.append("polar field (self-consistent)")
                hr0 = pres.hr
            log("long_range: bound sheets " + ", ".join(f"{s.left}|{s.right} {s.sigma:+.4f} C/m2"
                                                         + ("" if s.significant else " (not applied)")
                                                         for s in pres.sheets))
    res = LongRangeResult(hr=hr0, atoms=atoms, geometry=geom, applied=applied, lineup=lineup, polar=pres,
                          flags=flags, options=dict(labels=None if labels is None else "given", align=str(align),
                                                    polar=str(polar), steps=str(steps), device=dev,
                                                    polar_sheets=polar_sheets, space_charge=space_charge),
                          elapsed=time.time() - t0)
    log(res.summary())
    return res
