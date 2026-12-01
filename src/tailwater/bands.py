"""Band structures (with orbital-projected "fat" bands) and densities of states — the Band structure and Density of
states tabs of the desktop app.

    res = band_structure(hr, structure=atoms, project="element")
    res.plot(fat=True); res.gap()
    d = dos(hr, mesh=24, project="element", structure=atoms); d.plot()

Energies are on the Tailwater zero (E_F for metals, VBM for gapped systems).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .hr import as_hr, eig, eig_weights, orbital_groups

__all__ = ["band_structure", "BandsResult", "dos", "DOSResult", "plot_bands", "DENSE_BANDS_MAX",
           "NEAR_FERMI_BANDS"]

DENSE_BANDS_MAX = 3000          # above this many orbitals bands are computed near E_F only (shift-invert)
NEAR_FERMI_BANDS = 60
FAT_BANDS_MAX = 2000            # dense eigenvectors needed for projections


@dataclass
class BandsResult:
    """Band structure along a path. ``energies`` (K, nb); ``weights`` (G, K, nb) when projected."""
    kpts: np.ndarray
    x: np.ndarray
    energies: np.ndarray
    ticks: List[Tuple[float, str]]
    breaks: List[float] = field(default_factory=list)
    weights: Optional[np.ndarray] = None
    groups: List[str] = field(default_factory=list)
    label: str = "Tailwater"
    near_fermi: bool = False

    def gap(self, tol: float = 1e-3) -> dict:
        """Gap along the path around E = 0: {gap, vbm, cbm, k_vbm, k_cbm, direct} (gap 0 for a metal)."""
        E = self.energies
        occ = np.sum(E <= tol, axis=1)
        n = int(np.bincount(occ).argmax())
        if n == 0 or n >= E.shape[1]:
            return dict(gap=None, metal=None, note="no states on one side of E = 0 along this path")
        vb, cb = E[:, n - 1], E[:, n]
        iv, ic = int(vb.argmax()), int(cb.argmin())
        g = float(cb[ic] - vb[iv])
        return dict(gap=max(g, 0.0), metal=g <= 0, vbm=float(vb[iv]), cbm=float(cb[ic]),
                    k_vbm=self.kpts[iv].tolist(), k_cbm=self.kpts[ic].tolist(), direct=iv == ic,
                    direct_gap=float(np.min(cb - vb)))

    def as_dict(self) -> dict:
        x = np.asarray(self.x)
        cuts = sorted({int(np.searchsorted(x, b, side="right")) for b in self.breaks if 0 < np.searchsorted(x, b) < len(x)})
        return dict(kpts=self.kpts.tolist(), x=self.x.tolist(), energies=self.energies.tolist(),
                    ticks_xl=[[float(a), b] for a, b in self.ticks], breaks=list(map(float, self.breaks)),
                    weights=None if self.weights is None else self.weights.tolist(), groups=self.groups,
                    label=self.label, near_fermi=self.near_fermi,
                    # the desktop app's band payload, so a saved result opens in its Band structure tab
                    k_dist=self.x.tolist(), k_frac=self.kpts.tolist(), ticks=[float(a) for a, _ in self.ticks],
                    labels=[b for _, b in self.ticks], segments=[0] + cuts + [len(x)],
                    series=[dict(tag="raw", energies=self.energies.T.tolist())], near_fermi_only=self.near_fermi)

    @classmethod
    def from_dict(cls, d):
        ticks = d.get("ticks_xl") or [list(t) for t in zip(d.get("ticks", []), d.get("labels", []))]
        return cls(np.asarray(d["kpts"]), np.asarray(d["x"]), np.asarray(d["energies"]),
                   [tuple(t) for t in ticks], d.get("breaks", []),
                   None if d.get("weights") is None else np.asarray(d["weights"]), d.get("groups", []),
                   d.get("label", "Tailwater"), d.get("near_fermi", False))

    def save(self, path, **kw):
        from .results import save_result
        return save_result(path, "bands", self.as_dict(), **kw)

    def to_csv(self, path):
        """x, k1, k2, k3, then one column per band."""
        cols = np.column_stack([self.x, self.kpts, self.energies])
        hdr = "x_invA,k1,k2,k3," + ",".join(f"band{b}" for b in range(self.energies.shape[1]))
        np.savetxt(path, cols, delimiter=",", header=hdr, comments="")
        return str(path)

    def plot(self, ax=None, emin=-6.0, emax=6.0, fat=True, group=None, color="C0", scale=40.0, dft=None,
             **kw):
        """Bands; with projections and ``fat=True`` one coloured marker layer per group (or just ``group``).
        ``dft=(x, E)`` overlays reference bands (e.g. DFT) as dashed lines."""
        return plot_bands([self], ax=ax, emin=emin, emax=emax, fat=fat, group=group, color=color, scale=scale,
                          dft=dft, **kw)


def plot_bands(results: Sequence[BandsResult], ax=None, emin=-6.0, emax=6.0, fat=True, group=None, color=None,
               scale=40.0, dft=None, legend=True):
    """Overlay several band structures on the same path (raw vs long-range vs fine-tuned, ...)."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))
    for i, r in enumerate(results):
        c = color if (color and len(results) == 1) else f"C{i}"
        for b in range(r.energies.shape[1]):
            ax.plot(r.x, r.energies[:, b], color=c, lw=0.9, label=r.label if b == 0 else None)
        if fat and r.weights is not None:
            sel = range(len(r.groups)) if group is None else [r.groups.index(group)]
            for g in sel:
                xx = np.repeat(r.x[:, None], r.energies.shape[1], 1)
                m = (r.energies > emin) & (r.energies < emax)
                ax.scatter(xx[m], r.energies[m], s=scale * r.weights[g][m], alpha=0.5, lw=0,
                           color=f"C{(g + 1) % 10}", label=r.groups[g])
    if dft is not None:
        xd, Ed = dft
        Ed = np.atleast_2d(np.asarray(Ed))
        for b in range(Ed.shape[1]):
            ax.plot(xd, Ed[:, b], "k--", lw=0.7, label="reference" if b == 0 else None)
    r0 = results[0]
    for x, lbl in r0.ticks:
        ax.axvline(x, color="0.7", lw=0.6)
    ax.set_xticks([t[0] for t in r0.ticks])
    ax.set_xticklabels([t[1] for t in r0.ticks])
    ax.axhline(0, color="0.5", lw=0.6, ls=":")
    ax.set_xlim(r0.x[0], r0.x[-1])
    ax.set_ylim(emin, emax)
    ax.set_ylabel("E (eV)")
    if legend and (len(results) > 1 or r0.weights is not None or dft is not None):
        ax.legend(fontsize=8, loc="upper right")
    return ax


def band_structure(hr, path="auto", structure=None, project=None, atoms: Optional[Sequence[int]] = None,
                   density: float = 40.0, near_fermi: Optional[bool] = None, n_bands: int = NEAR_FERMI_BANDS,
                   device: str = "cpu", label: str = "Tailwater", vacuum_axes=None, folder=None,
                   density_scale: Optional[float] = None) -> BandsResult:
    """Band structure along a k-path.

    path : "auto" (seekpath on ``structure``, in the input cell's frame; slabs keep in-plane segments),
        a node list ``[{label, k, jump}]`` / ``[(label, k)]``, or an explicit (N, 3) array of fractional k.
    project : None, "element", "shell", "element_shell", "atom", "atoms" (with ``atoms=[...]``) or a dict of
        custom orbital groups — returns fat-band weights.
    density : k-points per 1/Angstrom of path
        (default 40).
    density_scale : the desktop app's "density" setting instead: a multiplier on 40 / 20 / 8 points per 1/Angstrom
        (up to 500 / 3000 / more orbitals), total clipped to 60-1500 points. Overrides ``density``.
    near_fermi : compute only the ``n_bands`` states nearest E = 0 by shift-invert (default: automatically above
        3000 orbitals). Projections need dense eigenvectors (up to 2000 orbitals).
    """
    from .structure import kpath, kpath_points
    hr = as_hr(hr)
    cell = hr.cell if hr.cell is not None else (None if structure is None else
                                                np.asarray(_cell_of(structure), float))
    if cell is None:
        raise ValueError("Need the cell: the Hamiltonian carries none, pass structure=.")
    if density_scale is not None and not (isinstance(path, np.ndarray) and path.ndim == 2):
        nodes0 = kpath(structure, vacuum_axes_=vacuum_axes) if isinstance(path, str) and structure is not None \
            else (None if isinstance(path, str) else list(path))
        if nodes0 is not None:
            L = float(kpath_points(nodes0, cell, 40.0)[1][-1])
            nw0 = hr.num_wann
            per = 40.0 if nw0 <= 500 else (20.0 if nw0 <= DENSE_BANDS_MAX else 8.0)
            if L > 0:
                density = float(np.clip(L * per * float(density_scale), 60, 1500)) / L
    if isinstance(path, str):
        if path != "auto":
            raise ValueError("path must be 'auto', a node list or an (N, 3) array")
        if structure is None:
            raise ValueError("path='auto' needs structure= (seekpath).")
        nodes = kpath(structure, vacuum_axes_=vacuum_axes)
        kpts, x, ticks, breaks = kpath_points(nodes, cell, density)
    elif isinstance(path, np.ndarray) and path.ndim == 2 and path.shape[1] == 3:
        kpts = path.astype(float)
        from .conventions import recip
        seg = np.linalg.norm(np.diff(kpts, axis=0) @ recip(cell), axis=1)
        x = np.concatenate([[0.0], np.cumsum(seg)])
        ticks, breaks = [(0.0, ""), (float(x[-1]), "")], []
    else:
        kpts, x, ticks, breaks = kpath_points(list(path), cell, density)
    nw = hr.num_wann
    near = (nw > DENSE_BANDS_MAX) if near_fermi is None else bool(near_fermi)
    if project is not None and nw > FAT_BANDS_MAX:
        raise ValueError(f"Projected bands need dense eigenvectors; {nw} orbitals exceeds {FAT_BANDS_MAX}.")
    weights, glabels = None, []
    if near:
        E = np.array([hr.eigsh_near_fermi(k, 0.0, num=n_bands) for k in kpts])
    elif project is not None:
        grp = orbital_groups(hr, project, atoms=atoms, structure=structure, folder=folder)
        E, weights = eig_weights(hr, kpts, grp, device=device)
        glabels = [g[0] for g in grp]
    else:
        E = eig(hr, kpts, device=device)
    return BandsResult(kpts, x, E, ticks, breaks, weights, glabels, label, near)


def _cell_of(structure):
    if hasattr(structure, "cell"):
        return np.asarray(structure.cell)
    return np.asarray(structure.lattice.matrix)


# ------------------------------------------------------------------ DOS
@dataclass
class DOSResult:
    energies: np.ndarray
    dos: np.ndarray                          # states / eV / cell
    pdos: Optional[np.ndarray] = None        # (G, nE)
    groups: List[str] = field(default_factory=list)
    method: str = ""
    label: str = "Tailwater"

    def electrons_below(self, e=0.0) -> float:
        """Integrated DOS up to ``e`` (states per cell, spinor states counted individually)."""
        m = self.energies <= e
        from ._compat import trapezoid
        return float(trapezoid(self.dos[m], self.energies[m])) if m.sum() > 1 else 0.0

    def as_dict(self):
        return dict(energies=self.energies.tolist(), dos=self.dos.tolist(),
                    pdos=None if self.pdos is None else self.pdos.tolist(), groups=self.groups,
                    method=self.method, label=self.label,
                    # the desktop app's DOS payload, so a saved result opens in its Density of states tab
                    series=[dict(tag="raw", energies=self.energies.tolist(), dos=self.dos.tolist())])

    @classmethod
    def from_dict(cls, d):
        return cls(np.asarray(d["energies"]), np.asarray(d["dos"]),
                   None if d.get("pdos") is None else np.asarray(d["pdos"]), d.get("groups", []),
                   d.get("method", ""), d.get("label", "Tailwater"))

    def save(self, path, **kw):
        from .results import save_result
        return save_result(path, "dos", self.as_dict(), **kw)

    def to_csv(self, path):
        cols = [self.energies, self.dos] + ([] if self.pdos is None else list(self.pdos))
        hdr = "energy_eV,dos_states_per_eV_cell" + "".join(f",{g}" for g in self.groups)
        np.savetxt(path, np.column_stack(cols), delimiter=",", header=hdr, comments="")
        return str(path)

    def plot(self, ax=None, emin=None, emax=None, **kw):
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(self.energies, self.dos, color="k", lw=1.0, label=f"{self.label} total")
        if self.pdos is not None:
            for g, p in zip(self.groups, self.pdos):
                ax.plot(self.energies, p, lw=0.9, label=g)
        ax.axvline(0, color="0.5", lw=0.6, ls=":")
        ax.set_xlabel("E (eV)")
        ax.set_ylabel("DOS (states/eV/cell)")
        ax.set_xlim(emin if emin is not None else self.energies[0], emax if emax is not None else self.energies[-1])
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
        return ax


def dos(hr, mesh=12, emin: float = -6.0, emax: float = 6.0, n_e: int = 1201, method: str = "auto",
        smearing: str = "tetrahedron", sigma: float = 0.05, project=None, structure=None, atoms=None,
        vacuum_axes: Sequence[int] = (), device: str = "cpu", label: str = "Tailwater", folder=None,
        kpm_moments: int = 2048, kpm_vectors: int = 4, verbose: bool = False) -> DOSResult:
    """Density of states per cell.

    method : "auto" (exact diagonalisation up to a few thousand orbitals, KPM above), "exact" or "kpm" — the
        ``BulkDOS`` engine. ``smearing`` "tetrahedron" (no broadening; needs >= 2 points per periodic axis) or
        "gaussian" (``sigma`` eV).
    project : orbital groups (see :func:`tailwater.hr.orbital_groups`) for a partial DOS, computed by the
        tetrahedron method from dense eigenvectors (exact path only; the partial DOS sums to the total)."""
    from .wannier_wizard import BulkDOS, broaden, tetrahedron_dos
    hr = as_hr(hr)
    mesh = [int(mesh)] * 3 if np.isscalar(mesh) else [int(m) for m in mesh]
    for a in vacuum_axes:
        mesh[int(a)] = 1
    if project is None:
        kw = dict(k_mesh=tuple(mesh), energies=(float(emin), float(emax)), verbose=verbose, device=device,
                  method=method, NC=int(kpm_moments), NV=int(kpm_vectors))
        if smearing == "gaussian":
            kw.update(smearing="gaussian", sigma=float(sigma))
        res = BulkDOS(hr, **kw).run()
        return DOSResult(np.asarray(res.energies), np.asarray(res.dos), method=f"{method}/{smearing}", label=label)
    if hr.num_wann > FAT_BANDS_MAX:
        raise ValueError(f"Projected DOS needs dense eigenvectors; {hr.num_wann} orbitals exceeds {FAT_BANDS_MAX}.")
    grp = orbital_groups(hr, project, atoms=atoms, structure=structure, folder=folder)
    axes = [np.arange(m) / m for m in mesh]
    ks = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    E, W = eig_weights(hr, ks, grp, device=device)
    energies = np.linspace(emin, emax, int(n_e))
    use_tet = smearing == "tetrahedron" and all(m >= 2 for m in mesh)
    if use_tet:
        e4 = E.reshape(*mesh, -1)
        w5 = np.moveaxis(W, 0, -1).reshape(*mesh, E.shape[1], len(grp))
        total = tetrahedron_dos(e4, energies, lattice=hr.cell)                    # (nE,)
        part = np.asarray(tetrahedron_dos(e4, energies, weights=w5, lattice=hr.cell)).T   # (G, nE)
    else:
        nk = len(ks)
        total = broaden(E.ravel(), energies, sigma) / nk
        part = np.stack([broaden(E.ravel(), energies, sigma, weights=W[g].ravel()) / nk for g in range(len(grp))])
    return DOSResult(energies, np.asarray(total).ravel(), np.asarray(part), [g[0] for g in grp],
                     method=("tetrahedron" if use_tet else f"gaussian σ={sigma}"), label=label)
