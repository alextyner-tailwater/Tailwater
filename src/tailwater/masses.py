"""Band edges and effective masses (the desktop app's "Effective masses" card).

    r = effective_masses(hr, structure=atoms)             # VBM and CBM of a gapped system
    r = effective_masses(hr, structure=atoms, k=[0, 0, 0], band=12)
    r.summary()

Masses are in units of the free-electron mass; negative for holes at a maximum. Directional masses come from
parabola fits along crystal directions (towards each high-symmetry point and along the reciprocal axes); the full
mass tensor (principal masses, DOS and conductivity averages) is given for a non-degenerate band or Kramers pair.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from . import _bandtools as BT
from .hr import as_hr

__all__ = ["effective_masses", "band_extrema", "MassesResult", "masses_at", "unique_masses"]

masses_at = BT.masses_at
unique_masses = BT.unique_masses
FAT_BANDS_MAX = 2000


def _cell_and_vac(hr, structure, vacuum_axes):
    from .structure import vacuum_axes as _vac
    cell = np.asarray(hr.cell if hr.cell is not None else
                      (structure.cell if hasattr(structure, "cell") else structure.lattice.matrix), float)
    vac = list(vacuum_axes) if vacuum_axes is not None else (_vac(structure) if structure is not None else [])
    return cell, vac


def _hs_points(structure, vacuum_axes=None):
    if structure is None:
        return []
    from .structure import kpath
    out = {}
    try:
        for n in kpath(structure, vacuum_axes_=vacuum_axes):
            if n["label"] and n["label"] not in out:
                out[n["label"]] = n["k"]
    except Exception:
        pass
    return list(out.items())


def band_extrema(hr, structure=None, vacuum_axes=None, n_grid: int = 10, device: str = "cpu") -> dict:
    """VBM / CBM of a gapped system, refined from a k-grid and the high-symmetry points:
    ``{VBM: {k, band, energy}, CBM: {...}, gap, n_occ}``. Raises ValueError for a metal."""
    hr = as_hr(hr)
    cell, vac = _cell_and_vac(hr, structure, vacuum_axes)
    hs = _hs_points(structure, vac)
    return BT.find_extrema(hr, cell, vacuum_axes=vac, n_grid=n_grid, candidates=[k for _, k in hs], device=device)


@dataclass
class MassesResult:
    points: List[dict]
    gap: Optional[float] = None
    n_occ: Optional[int] = None

    def summary(self) -> str:
        lines = []
        if self.gap is not None:
            lines.append(f"gap {self.gap:.3f} eV ({self.n_occ} occupied states)")
        for p in self.points:
            lab = f" ({p['k_label']})" if p.get("k_label") else ""
            lines.append(f"{p['name']}: k = {np.round(p['k'], 4).tolist()}{lab}, E = {p['energy']:+.3f} eV, "
                         f"band {p['band']}")
            for row in p["directional"]:
                ms = ", ".join(f"{m['m']:+.3f}" for m in row["masses"])
                lines.append(f"   {row['direction']:>8s}: m* = {ms} m_e")
            if p.get("tensor"):
                t = p["tensor"]
                lines.append("   principal: " + ", ".join(f"{x['m']:+.3f}" for x in t["principal"])
                             + (f"; m_dos {t['m_dos']:.3f}, m_cond {t['m_cond']:.3f}" if t.get("m_dos") else ""))
            if p.get("warning"):
                lines.append("   note: " + p["warning"])
        return "\n".join(lines)

    def as_dict(self):
        return dict(points=self.points, gap=self.gap, n_occ=self.n_occ)

    def save(self, path, **kw):
        from .results import save_result
        return save_result(path, "masses", json.loads(json.dumps(self.as_dict(), default=float)), **kw)


def effective_masses(hr, structure=None, k: Optional[Sequence[float]] = None, band: Optional[int] = None,
                     vacuum_axes=None, h: float = 0.008, device: str = "cpu") -> MassesResult:
    """Effective masses at the band edges (default) or at fractional ``k`` for ``band``.

    The structure supplies the high-symmetry points used as starting points and as named directions; without it
    only the reciprocal axes are used. Dense diagonalisation (up to 2000 orbitals)."""
    hr = as_hr(hr)
    if hr.num_wann > FAT_BANDS_MAX:
        raise ValueError(f"Effective masses use dense diagonalisation; {hr.num_wann} orbitals exceeds {FAT_BANDS_MAX}.")
    cell, vac = _cell_and_vac(hr, structure, vacuum_axes)
    hs = _hs_points(structure, vac)
    gap = n_occ = None
    if k is None:
        ex = BT.find_extrema(hr, cell, vacuum_axes=vac, candidates=[kk for _, kk in hs], device=device)
        gap, n_occ = ex["gap"], ex["n_occ"]
        targets = [("VBM (holes)", ex["VBM"]["k"], ex["VBM"]["band"]),
                   ("CBM (electrons)", ex["CBM"]["k"], ex["CBM"]["band"])]
    else:
        if band is None:
            raise ValueError("Give band= with k=.")
        targets = [("selected point", [float(x) for x in k], int(band))]
    pts = []
    for name, kk, b in targets:
        r = BT.masses_at(hr, cell, kk, b, vacuum_axes=vac, directions=hs, h=h, device=device)
        for row in r["directional"]:
            row["masses"] = BT.unique_masses(row)
        r["name"] = name
        r["k_label"] = next((lbl for lbl, q in hs if np.allclose(np.asarray(q) % 1, np.asarray(kk) % 1, atol=1e-4)),
                            None)
        pts.append(r)
    return MassesResult(pts, gap, n_occ)
