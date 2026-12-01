"""Fermi surfaces: bands crossing an energy, as triangle meshes (3D) or contours (2D), clipped to the first
Brillouin zone (the desktop app's Fermi surface tab).

    fs = fermi_surface(hr, structure=atoms, n=32)
    fs.plot()                       # matplotlib 3D / 2D
    fs.to_bxsf("Cu.bxsf")           # XCrySDen / FermiSurfer
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import _bandtools as BT
from .conventions import recip
from .hr import as_hr, eig

__all__ = ["fermi_surface", "FermiSurfaceResult", "bz_edges", "in_first_bz"]

bz_edges = BT.bz_edges
in_first_bz = BT.in_ws
FAT_BANDS_MAX = 2000


@dataclass
class FermiSurfaceResult:
    bands: List[dict]                 # {band, kind: mesh|lines, verts/faces or seg, attr}
    bz: List                          # BZ edges (polylines, Cartesian 1/A)
    periodic: List[int]
    level: float
    b: np.ndarray                     # reciprocal vectors (rows)
    dim: int
    color: str = "band"
    points: List[dict] = field(default_factory=list)     # labelled high-symmetry points (Cartesian)
    grid: Optional[np.ndarray] = None                     # (n1, n2, n3, nb) energies of the crossing bands
    grid_bands: List[int] = field(default_factory=list)

    def as_dict(self):
        return dict(bands=self.bands, bz=self.bz, periodic=self.periodic, level=self.level,
                    b=np.asarray(self.b).tolist(), dim=self.dim, color=self.color, points=self.points)

    def save(self, path, **kw):
        from .results import save_result
        return save_result(path, "fermi", self.as_dict(), **kw)

    def plot(self, ax=None, alpha=0.6):
        import matplotlib.pyplot as plt
        if self.dim == 3:
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            if ax is None:
                fig = plt.figure(figsize=(6, 6))
                ax = fig.add_subplot(projection="3d")
            for i, b in enumerate(self.bands):
                V, F = np.asarray(b["verts"]), np.asarray(b["faces"], int)
                if len(F):
                    ax.add_collection3d(Poly3DCollection(V[F], alpha=alpha, facecolor=f"C{i}", edgecolor="none"))
            for line in self.bz:
                L = np.asarray(line)
                ax.plot(L[:, 0], L[:, 1], L[:, 2], color="k", lw=0.6)
            for p in self.points:
                ax.text(*p["k"], p["label"], fontsize=8)
            lim = np.abs(np.concatenate([np.asarray(x) for x in self.bz])).max() if self.bz else 1.0
            for s in ("x", "y", "z"):
                getattr(ax, f"set_{s}lim")(-lim, lim)
            ax.set_box_aspect((1, 1, 1))
        else:
            if ax is None:
                _, ax = plt.subplots(figsize=(5, 5))
            for i, b in enumerate(self.bands):
                S = np.asarray(b["seg"]).reshape(-1, 2, 3)
                for s in S:
                    ax.plot(s[:, 0], s[:, 1], color=f"C{i}", lw=1.0)
            for line in self.bz:
                L = np.asarray(line)
                ax.plot(L[:, 0], L[:, 1], color="k", lw=0.6)
            ax.set_aspect("equal")
        return ax

    def to_bxsf(self, path):
        """Write the crossing bands on the periodic grid as an XCrySDen BXSF file (general grid, endpoints
        included). E_F written as ``level``."""
        if self.grid is None:
            raise ValueError("This result holds no energy grid (computed with keep_grid=False).")
        G = self.grid
        n1, n2, n3, nb = G.shape
        Gp = np.concatenate([G, G[:1]], 0)
        Gp = np.concatenate([Gp, Gp[:, :1]], 1)
        Gp = np.concatenate([Gp, Gp[:, :, :1]], 2)
        with open(path, "w") as f:
            f.write(f"BEGIN_INFO\n  Fermi Energy: {self.level:.6f}\nEND_INFO\nBEGIN_BLOCK_BANDGRID_3D\n tailwater\n"
                    f" BEGIN_BANDGRID_3D_tailwater\n {nb}\n {n1 + 1} {n2 + 1} {n3 + 1}\n 0.0 0.0 0.0\n")
            for v in np.asarray(self.b):
                f.write(" " + " ".join(f"{x:.8f}" for x in v) + "\n")
            for j, band in enumerate(self.grid_bands):
                f.write(f" BAND: {band + 1}\n")
                vals = Gp[..., j].ravel(order="C")
                for s in range(0, len(vals), 6):
                    f.write(" " + " ".join(f"{x:.6f}" for x in vals[s:s + 6]) + "\n")
            f.write(" END_BANDGRID_3D\nEND_BLOCK_BANDGRID_3D\n")
        return str(path)


def fermi_surface(hr, structure=None, n: int = 24, level: float = 0.0, color: str = "band", vacuum_axes=None,
                  max_bands: int = 12, device: str = "cpu", keep_grid: bool = True, progress=None) -> FermiSurfaceResult:
    """Fermi surface at ``level`` (eV, Tailwater zero) on an n^3 (n^2 for slabs) grid.

    ``color="velocity"`` attaches ``|dE/dk|`` (eV Angstrom) per vertex. Kramers-degenerate partner bands are drawn
    once. Needs at least two periodic directions."""
    from .masses import _cell_and_vac, _hs_points
    hr = as_hr(hr)
    if hr.num_wann > FAT_BANDS_MAX:
        raise ValueError(f"{hr.num_wann} orbitals is too many for a Fermi-surface grid (limit {FAT_BANDS_MAX}).")
    cell, vac = _cell_and_vac(hr, structure, vacuum_axes)
    res = BT.fermi_surface(hr, cell, vacuum_axes=vac, n=n, e_level=float(level), color=color, device=device,
                           max_bands=max_bands, progress=progress or (lambda *_: None))
    B = recip(cell)
    per = res["periodic"]
    pts = []
    for lbl, k in _hs_points(structure, vac):
        k = np.asarray(k, float)
        imgs = [k + np.array(m) for m in itertools.product((-1, 0, 1), repeat=3)]
        kc = min((x @ B for x in imgs), key=np.linalg.norm)
        if all(abs((kc @ np.linalg.inv(B))[a]) < 1e-6 for a in range(3) if a not in per):
            same = next((q for q in pts if np.allclose(q["k"], np.round(kc, 4), atol=1e-3)), None)
            if same:
                same["label"] += f"|{lbl}"
            else:
                pts.append(dict(label=lbl, k=np.round(kc, 4).tolist()))
    grid, gb = None, []
    if keep_grid and len(per) == 3:
        gb = sorted(b["band"] for b in res["bands"])
        axes = [np.arange(n) / n for _ in range(3)]
        ks = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        E = eig(hr, ks, device=device)
        grid = E[:, gb].reshape(n, n, n, len(gb))
    return FermiSurfaceResult(res["bands"], res["bz"], per, res["level"], np.asarray(res["b"]), res["dim"],
                              res["color"], pts, grid, gb)
