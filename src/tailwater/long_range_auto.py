"""Automatic long-range corrections with a step-by-step report (the desktop app's long-range panel).

Examples::

    res = auto(hr, atoms, latents=hr.meta.get("long_range_latents"))   # with the per-atom values from the service
    res = auto(hr, atoms)                                               # without them: alignment from the physics
    print(res.summary()); res.hr                                        # report and corrected SparseHR

Steps, applied in this order, each ``"auto"``, ``"on"`` or ``"off"``. Each adds per-atom on-site shifts and does
nothing when its trigger is absent:

1. **Band alignment** (the long-range shift): one shift per atom, a Gaussian neighbour average (width 2.5 Å) of the
   per-atom values. The current Tailwater model builds it into every Hamiltonian, so here it is only reported
   (``"off"`` removes it). Without the per-atom values, a neutrality-based alignment runs when at least two materials
   are found.
2. **Interface dipole** from the oxygen density across the interface (Kita and Toriumi), smoothed in the same way.
   Calibrated only at SiO2 | oxide contacts, so it applies only there.
3. **Polar fields**: a self-consistent planar field (bound charges from the uncorrected Hamiltonian) for layers of a
   polar compound or slabs with vacuum. It adds a field only where a layer carries a significant bound charge.
4. **Learned electrostatics**: off and left out of the report unless requested (``electrostatics="on"``).

``latents`` is a dict or ``.npz`` (``lr_heads.npz``) with the per-atom values returned by
``Client(return_long_range=True)``; it is available as ``hr.meta["long_range_latents"]``.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

from typing import Optional

import numpy as np

__all__ = ["auto", "AutoLongRangeResult", "load_latents", "plan", "WIDE_GAP_EV", "STEPS"]

STEPS = ("alignment", "dipole", "polar", "electrostatics")
WIDE_GAP_EV = 3.0
_STAGE = dict(alignment="Long-range shift (smoothed, built in)", dipole="Kita-Toriumi oxygen-density model (lr_rules)",
              polar="polar-field step (long_range)", electrostatics="learned electrostatics head (experimental)")
_LABEL = dict(alignment="Band alignment", dipole="Interface dipole (oxygen density)", polar="Polar fields",
              electrostatics="Learned interface electrostatics")


def load_latents(src, atoms=None) -> dict:
    """Per-atom long-range head outputs from a dict or an ``lr_heads.npz``; checks the atom count/positions."""
    if isinstance(src, dict):
        d = dict(src)
    else:
        z = np.load(src, allow_pickle=False)
        d = {k: z[k] for k in z.files}
    if atoms is not None:
        n = len(atoms)
        for k in ("phi", "V", "V_slab"):
            if k in d and len(np.atleast_1d(d[k])) != n:
                raise ValueError(f"latents[{k!r}] has {len(np.atleast_1d(d[k]))} entries, the structure {n} atoms")
        if "positions" in d and not _same_sites(np.asarray(d["positions"], float), atoms):
            raise ValueError("The latents were computed for different atomic positions.")
    return d


def _same_sites(pos, atoms, tol=1e-3):
    """True when ``pos`` are ``atoms``' positions up to lattice vectors (the API returns them wrapped into the cell)."""
    p0 = np.asarray(atoms.positions, float)
    if pos.shape != p0.shape:
        return False
    cell = np.asarray(atoms.cell, float)
    if not np.any(cell) or abs(np.linalg.det(cell)) < 1e-9:
        return bool(np.allclose(pos, p0, atol=tol))
    f = (pos - p0) @ np.linalg.inv(cell)
    f -= np.round(f)
    return bool(np.abs(f @ cell).max() < tol)


@dataclass
class AutoLongRangeResult:
    result: object                  # tailwater.LongRangeResult (corrected hr in .hr)
    report: dict                    # headline, materials, geometry, steps [{key, name, stage, mode, status, reason}]
    U: np.ndarray                   # per-atom on-site shift applied (eV)
    method: str = "physics"

    @property
    def hr(self):
        return self.result.hr

    def summary(self) -> str:
        lines = [self.report["headline"]]
        for s in self.report["steps"]:
            lines.append(f"  {s['name']} ({s['stage']}, {s['mode']}): {s['status']} — {s['reason']}")
        if np.any(self.U):
            lines.append(f"  per-atom shifts U: {self.U.min():+.3f} .. {self.U.max():+.3f} eV")
        return "\n".join(lines)

    def save(self, directory, figures: bool = True):
        import json
        from pathlib import Path
        self.result.save(str(directory), figures=figures)
        (Path(directory) / "auto_report.json").write_text(json.dumps(self.report, indent=1, default=float))
        np.savez_compressed(Path(directory) / "atom_shifts.npz", U_eV=self.U)
        return str(directory)


def _layer_kinds(A, atoms, margin=3.0):
    """Metal / gapped and each layer's gap around E_F from the detection pass's own spectrum (no extra
    diagonalisation). Used for the electrostatics head's 'metal or wide-gap insulator' rule."""
    from .lineup import ANIONS as ANION_SET, METALLIC_ELEMENTS as METAL_SET
    from .polar import stacking_frame
    p = A.polar
    Es, Ps = p.spectrum
    mu = float(p.mu)
    nrm, _, L = stacking_frame(atoms.cell, int((A.geometry or {}).get("axis", 2)))
    sc = np.mod(atoms.positions @ nrm, L)
    syms = np.array(atoms.get_chemical_symbols())
    out = []
    for r in p.regions:
        if r.vacuum or not len(r.atoms):
            continue
        rel = np.mod(sc[r.atoms] - r.lo, L)
        Lr = r.hi - r.lo
        m = min(margin, 0.3 * Lr)
        inner = r.atoms[(rel > m) & (rel < Lr - m)]
        inner = inner if len(inner) else r.atoms
        w = Ps[:, :, inner].sum(-1) / (len(inner) * Es.shape[0])
        grid = np.arange(mu - 6.0, mu + 6.0, 0.02)
        sel = np.abs(Es - mu) < 6.5
        ev, wv = Es[sel], w[sel]
        dos = np.zeros_like(grid)
        for c in range(0, len(ev), 4000):
            dos += (wv[c:c + 4000, None] * np.exp(-0.5 * ((grid[None] - ev[c:c + 4000, None]) / 0.08) ** 2)).sum(0)
        dos /= 0.08 * np.sqrt(2 * np.pi)
        empty = dos < 0.02
        gap, i = 0.0, 0
        while i < len(grid):
            if empty[i]:
                j = i
                while j + 1 < len(grid) and empty[j + 1]:
                    j += 1
                if grid[j] > mu - 2.5 and grid[i] < mu + 2.5 and i > 0 and j < len(grid) - 1:
                    gap = max(gap, float(grid[j] - grid[i]))
                i = j + 1
            else:
                i += 1
        sym = set(syms[r.atoms])
        if sym & ANION_SET:
            kind = "gapped"
        else:
            elemental_metal = len(sym - {"H"}) == 1 and (sym - {"H"}) <= METAL_SET
            kind = "metal" if (elemental_metal or gap < 0.3) else "gapped"
        f = "".join(f"{e}{n if n > 1 else ''}" for e, n in sorted(Counter(syms[r.atoms]).items()))
        out.append(dict(label=r.label, formula=f, kind=kind, gap=None if kind == "metal" else round(gap, 2),
                        n_atoms=int(len(r.atoms))))
    return out


def _report(st, o, geom, mats, n, kind, planar, vacuum, polar_on, secs, method, notes=(), rules=None):
    steps = [dict(key=k, name=_LABEL[k], stage=_STAGE[k], mode=o[k], status=st[k][0], reason=st[k][1]) for k in STEPS
             if k != "electrostatics" or o[k] == "on"]                 # learned electrostatics head: listed only when requested
    geo_txt = {"slab": "slab with vacuum", "superlattice": "planar stack, no vacuum", "bulk": "bulk"}.get(kind, kind)
    mat_txt = ", ".join(m["formula"] for m in mats) if mats else "1 material"
    return dict(headline=f"Detected {n} material{'s' if n != 1 else ''} ({mat_txt}), {geo_txt}.", materials=mats,
                geometry=dict(kind=kind, planar=planar, vacuum=vacuum), steps=steps, seconds=round(secs, 1),
                method=method, notes=list(notes), rules=rules)


def plan(hr, atoms, device="numpy", long_range_opts: Optional[dict] = None) -> dict:
    """What Auto would do (detection only, nothing applied): the same report as :func:`auto`."""
    return auto(hr, atoms, device=device, apply=False, long_range_opts=long_range_opts).report


def _mats_from_rules(rec, atoms):
    """The layers lr_rules found, as report rows (vacuum left out)."""
    syms = np.array(atoms.get_chemical_symbols())
    kind = dict(metal="metal", SiO2="gapped", oxide="gapped", other="other")
    out = []
    for q, l in enumerate(rec["layers"]):
        if l["cls"] == "vacuum" or not len(l["atoms"]):
            continue
        f = l.get("formula") or "".join(f"{e}{n if n > 1 else ''}" for e, n in sorted(Counter(syms[l["atoms"]]).items()))
        out.append(dict(label=f"L{q}", formula=str(f), kind=kind.get(l["cls"], "other"), cls=l["cls"], gap=None,
                        n_atoms=int(len(l["atoms"])), thick=round(float(l.get("thick", 0.0)), 1)))
    return out


def auto(hr, atoms, latents=None, alignment: str = "auto", dipole: str = "auto", polar: str = "auto",
         electrostatics: str = "off", device: str = "numpy", apply: bool = True, verbose: bool = False,
         long_range_opts: Optional[dict] = None, rules: Optional[dict] = None) -> AutoLongRangeResult:
    """Run the best-practice long-range rules on (hr, atoms) (module docstring). ``electrostatics`` "auto" means off.
    ``long_range_opts`` are passed to every ``tailwater.long_range`` call (e.g. ``zval=``, ``lineup_opts=``);
    ``rules`` is a precomputed ``lr_rules.recommend(atoms)``. The returned ``U`` is the total per-atom on-site shift
    relative to the raw model (built-in long-range shift included)."""
    from . import lr_rules as LR
    from .hr import as_hr
    from .lineup import _shifted_hr, orbital_atom_map
    from .long_range import LongRangeResult, long_range
    from .structure import to_ase
    o = dict(alignment=alignment, dipole=dipole, polar=polar, electrostatics=electrostatics)
    for k, v in o.items():
        if v not in ("auto", "on", "off"):
            raise ValueError(f"{k} must be 'auto', 'on' or 'off'")
    t0 = time.time()
    raw, atoms = as_hr(hr), to_ase(atoms)
    nat = len(atoms)
    if latents is None and getattr(raw, "meta", None) and raw.meta.get("long_range_latents"):
        latents = raw.meta["long_range_latents"]           # returned by the API (Client(return_long_range=True))
    lat = load_latents(latents, atoms) if latents is not None else None
    builtin = lat is not None and int(np.asarray(lat.get("stage1_applied", 0))) == 1 and "U_s1" in lat
    method = "built-in long-range shift + rules" if builtin else ("long-range head + rules" if lat is not None else "physics + rules")
    rec = rules or LR.recommend(atoms)
    feat = rec["features"]
    single = bool(feat["single_material"]) and not feat["vacuum"]
    lro = dict(long_range_opts or {})
    polar_wanted = polar == "on" or (polar == "auto" and not single and (feat["compound_layers"] or feat["vacuum"]))
    # A. detection on the RAW model H (built-in long-range shift taken out, as the polar step was validated): geometry, bound
    # sheets and the zero-field charges
    aoo = orbital_atom_map(raw, atoms)
    det = _shifted_hr(raw, -np.asarray(lat["U_s1"], float)[aoo]) if builtin else raw
    A = long_range(det, atoms, align=False, polar=polar_wanted, **lro,
                   polar_sheets="all" if polar == "on" else "significant", polar_opts=dict(mode="sheets_only"),
                   device=device, verbose=verbose)
    geom = dict(A.geometry or {})
    n = int(geom.get("n_domains", 1) or 1)
    kind = geom.get("kind", "bulk")
    vac_axes = list(geom.get("vacuum_axes") or [])
    vacuum = kind == "slab" or bool(vac_axes)
    planar = bool(geom.get("planar"))
    sheets = [x for x in (A.polar.sheets if A.polar is not None else []) if getattr(x, "significant", False)]
    q0 = None if A.polar is None else np.asarray(A.polar.q0, float)
    flags = [dict(f) for f in A.flags if f.get("flag") not in ("polar_skipped_geometry",)]
    H, applied, st = raw, [], {}
    U = np.asarray(lat["U_s1"], float).copy() if builtin else np.zeros(nat)
    mats = _mats_from_rules(rec, atoms)
    S = None

    def smoother():
        nonlocal S
        if S is None:
            S = LR.smoother(atoms)
        return S
    # 1. band alignment (long-range shift)
    if builtin:
        Us = np.asarray(lat["U_s1"], float)
        if alignment == "off":
            if apply:
                H = _shifted_hr(H, -Us[aoo])
                U -= Us
            st["alignment"] = ("skipped", "Built-in long-range shift removed (turned off).")
        elif single:
            st["alignment"] = ("applied", f"Built into the Hamiltonian. One material, so it is a no-op here "
                                          f"(shifts within {1000 * np.abs(Us).max():.2f} meV).")
        else:
            st["alignment"] = ("applied", f"Built into the Hamiltonian when it was computed: each atom's levels on a "
                                          f"common scale (U {Us.min():+.2f} to {Us.max():+.2f} eV, smoothed over 2.5 Å).")
    elif alignment == "off":
        st["alignment"] = ("skipped", "Turned off.")
    elif lat is not None and "phi" in lat:
        if not apply:
            st["alignment"] = ("would", "Long-range shifts (smoothed over 2.5 Å) would be applied.")
        else:
            Us, info = LR.stage1_shift(atoms, lat["phi"], S=smoother(), seg=rec.get("seg"))
            H = _shifted_hr(H, Us[aoo])
            U += Us
            applied.append("band alignment (smoothed long-range shift)")
            st["alignment"] = ("applied", f"Long-range shifts applied here (U {Us.min():+.2f} to {Us.max():+.2f} eV, "
                                          f"smoothed over 2.5 Å; zero kept on the {info['reference']}).")
    elif n < 2 and alignment != "on":
        st["alignment"] = ("skipped", "One material: nothing to align. The energy zero is left as it is.")
    elif not apply:
        st["alignment"] = ("would", f"{n} materials: bands would be placed on a common scale.")
    else:
        B = long_range(H, atoms, align=True, polar=False, device=device, verbose=verbose, **lro)
        if any("align" in a.lower() for a in B.applied):
            H = B.hr
            applied.append("band alignment (neutrality)")
            st["alignment"] = ("applied", f"{n} materials found; each one's bands placed on a common scale "
                                          "(neutrality alignment: this Hamiltonian has no long-range latents).")
        else:
            st["alignment"] = ("warn", "Alignment could not be completed; see the flags.")
        flags += [dict(f) for f in B.flags if f.get("source") != "polar"]
    # 2. oxygen-density dipole at SiO2 | oxide contacts
    kst = rec.get("kt_steps") or []
    if dipole == "off":
        st["dipole"] = ("skipped", "Turned off.")
    elif not kst:
        st["dipole"] = ("skipped", "Only calibrated at SiO2 | oxide contacts; none found." if not single
                        else "One material: no interface.")
    else:
        syms = np.array(atoms.get_chemical_symbols())

        def oxname(q):                                     # "Y oxide (Y32O42)": cations first, oxygen last
            l = rec["layers"][q]
            c = Counter(syms[l["atoms"]]) if len(l.get("atoms", [])) else Counter()
            f = "".join(f"{e}{c[e] if c[e] > 1 else ''}" for e in sorted(c, key=lambda e: (e == "O", e)))
            cat = "-".join(l.get("cations") or [e for e in sorted(c) if e != "O"])
            return f"{cat} oxide ({f})" if f else f"{cat} oxide"
        txt = "; ".join(f"SiO2 | {oxname(x['oxide'])}: oxygen-density ratio {x['ratio']:.2f} ({x['source']}) → step "
                        f"{x['step']:+.2f} eV" for x in kst)
        if not apply:
            st["dipole"] = ("would", txt)
        else:
            c = smoother() @ np.asarray(rec["kt_shift"], float)
            H = _shifted_hr(H, c[aoo])
            U += c
            applied.append("interface dipole (oxygen density)")
            st["dipole"] = ("forced" if dipole == "on" else "applied",
                            txt + ". Tested on one clean case (Ru gate stacks): direction robust, value ±0.1 eV.")
    # 3. polar fields
    pres, polar_on = None, False
    if polar == "off":
        st["polar"] = ("skipped", "Turned off.")
    elif not polar_wanted:
        st["polar"] = ("skipped", "One material without a surface: no bound charge to set up." if single else
                                  "No layer of a polar compound and no vacuum.")
    elif not planar:
        st["polar"] = ("skipped", "Not a planar stack, so no polar field is set up.")
    elif not sheets and polar != "on":
        st["polar"] = ("skipped", "Planar stack, but no significant bound charge between the layers.")
    elif q0 is None:
        st["polar"] = ("warn", "Bound charges could not be evaluated on this structure.")
    elif not apply:
        st["polar"] = ("would", "Significant bound charge: the field would be solved self-consistently.")
    else:
        C = long_range(H, atoms, align=False, polar=True, polar_sheets="all" if polar == "on" else "significant",
                       polar_opts=dict(bound_charge=q0), device=device, verbose=verbose,
                       **{k: v for k, v in lro.items() if k != "polar_opts"})
        pres = C.polar
        flags += [dict(f) for f in C.flags if f.get("source") == "polar"]
        if pres is not None and pres.applied:
            H, polar_on = C.hr, True
            applied.append("polar field (self-consistent, raw-H bound charges)")
            sh = ", ".join(f"{x.left}|{x.right} {x.sigma:+.3f} C/m²" for x in pres.sheets if x.significant) \
                or "bound charge present"
            st["polar"] = ("forced" if polar == "on" else "applied", f"Bound charge at {sh}; field solved self-consistently.")
        elif any(f.get("flag") == "polar_not_converged" for f in C.flags):
            st["polar"] = ("warn", "Polar layers found, but the field solver did not converge.")
        else:
            st["polar"] = ("skipped", "The field solver found nothing to apply.")
    # 4. learned electrostatics head: only on request
    if electrostatics != "on":
        st["electrostatics"] = ("skipped", "Off by default: no learned electrostatics head beats the built-in shift on the gate-stack "
                                           "tests (best practices 2026-11-23).")
    elif lat is None or ("V" not in lat and "V_slab" not in lat):
        st["electrostatics"] = ("warn", "No learned electrostatics head for this model.")
    elif not apply:
        st["electrostatics"] = ("would", "Interface dipoles would be added by the learned electrostatics head.")
    elif vacuum and vac_axes and vac_axes != [2]:
        st["electrostatics"] = ("warn", "The electrostatics head's slab electrostatics needs the vacuum along c.")
    else:
        V = np.asarray(lat["V_slab"] if (vacuum and "V_slab" in lat) else lat["V"], float).copy()
        V -= V.mean()
        U += V
        H = _shifted_hr(H, V[aoo])
        applied.append("learned interface electrostatics (electrostatics head, experimental)")
        st["electrostatics"] = ("forced", f"Interface dipoles added (V {V.min():+.2f} to {V.max():+.2f} eV). "
                                          "Experimental: not validated on gate stacks.")
    notes = [x for x in rec.get("notes", []) if not x.startswith("learned electrostatics head")]
    if feat.get("metal_contact"):
        notes = [x for x in notes if not x.startswith("metal contact")] + [
            "Metal contact: long-range shift only at the metal (settled for now; the learned electrostatics head's metal-contact labels "
            "are biased)."]
    notes = [("Oxide | oxide interface: abrupt polar terminations can carry dipoles of ±1.5 eV that no current step "
              "predicts; treat the lineup there as ±1.5 eV uncertain unless the interface is compensated (annealed / "
              "amorphous).") if x.startswith("oxide | oxide") else x for x in notes]
    secs = time.time() - t0
    res = LongRangeResult(hr=H, atoms=atoms, geometry=geom, applied=applied, lineup=None,
                          polar=pres if polar_on else None, flags=flags, options=dict(o, method=method), elapsed=secs)
    rsum = dict(features={k: (bool(v) if isinstance(v, (bool, np.bool_)) else int(v)) for k, v in feat.items()},
                steps=list(rec.get("steps", [])), layers=mats)
    rep = _report(st, o, geom, mats, n, kind, planar, vacuum, polar_on, secs, method, notes=notes, rules=rsum)
    return AutoLongRangeResult(res, rep, U, method)
