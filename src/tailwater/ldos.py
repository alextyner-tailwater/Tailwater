"""Spatially and chemically resolved local density of states.

Answers "where do the states at this energy live, and on what?" — per atom, per
species, or per orbital shell — from a Wannier Hamiltonian.

    from tailwater import local_dos, ldos_map

    # species-resolved DOS curves
    res = local_dos("wannier90_hr.npz", by="species", structure=structure)
    res.figure.savefig("ldos_species.png")

    # per-atom weight at one energy, for a spatial picture
    m = ldos_map("wannier90_hr.npz", energy=0.0, structure=structure)
    m.figure.savefig("ldos_map.png")          # matplotlib fallback
    m.to_xyz("ldos.xyz")                      # extended XYZ -> OVITO / OVITO Pro

Conventions, all inherited from the rest of the package:

* DOS is **states/eV per cell**; the group curves sum to the total DOS, which
  integrates to ``num_wann``. These are spinful SOC models, so no factor of 2.
* The energy zero is whatever the model carries — VBM for gapped systems,
  E_F for metals; the response ``meta.json`` says which.
* Sparse input (``SparseHR`` / ``.npz``) is used natively.

Two engines, same selection logic:

* **exact** — diagonalise H(k) and accumulate ``|<g|psi_nk>|^2`` per group. Exact
  projections, cost O(N^3) per k. Default below ``exact_max_orbitals``.
* **kpm** — Chebyshev moments of ``<v|T_n(H)|v>`` with the probe vector ``v``
  restricted to the group's orbitals, which is exactly the trace of the
  projected spectral operator. O(N) per group, so this is the route for large
  cells; cost grows with the NUMBER of groups, unlike the exact path.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import trapezoid

__all__ = ["OrbitalGroups", "LocalDOSResult", "LDOSMapResult",
           "orbital_groups", "local_dos", "ldos_map"]

# slot -> shell label, shared with tailwater.orbitals (18 legacy + V4 s'/p')
_SHELL_BOUNDS = ((2, "s"), (8, "p"), (18, "d"), (20, "s2"), (26, "p2"))


def _shell_of_slot(slot: int) -> str:
    for hi, name in _SHELL_BOUNDS:
        if slot < hi:
            return name
    return "?"


@dataclass
class OrbitalGroups:
    """A labelled partition of the Wannier orbitals.

    ``members[label]`` holds the global orbital indices in that group; every
    orbital belongs to exactly one group, so the group DOS curves sum to the
    total DOS.
    """
    members: Dict[str, np.ndarray]
    num_wann: int
    atom_of: Optional[np.ndarray] = None       # [num_wann] atom index per orbital
    species_of: Optional[List[str]] = None     # [num_wann] element symbol per orbital
    shell_of: Optional[List[str]] = None       # [num_wann] shell label per orbital
    positions: Optional[np.ndarray] = None     # [num_wann, 3] cartesian

    @property
    def labels(self) -> List[str]:
        return list(self.members)

    def __repr__(self) -> str:
        sizes = ", ".join(f"{k}:{len(v)}" for k, v in self.members.items())
        return f"OrbitalGroups({self.num_wann} orbitals -> {sizes})"


def _per_orbital_labels(num_wann, structure=None, active_projections=None,
                        positions=None):
    """-> (atom_of, species_of, shell_of). Uses the server's own per-atom slot
    listing when available, else falls back to grouping orbitals by position."""
    atom_of = np.full(num_wann, -1, dtype=int)
    species_of: List[Optional[str]] = [None] * num_wann
    shell_of: List[Optional[str]] = [None] * num_wann

    if active_projections:
        w = 0
        for a, entry in enumerate(active_projections):
            for slot in sorted(int(s) for s in entry["slots"]):
                if w >= num_wann:
                    raise ValueError(
                        f"active_projections describes more orbitals than the model has "
                        f"({num_wann}); is it from a different call?")
                atom_of[w] = a
                species_of[w] = str(entry.get("element", "?"))
                shell_of[w] = _shell_of_slot(slot)
                w += 1
        if w != num_wann:
            raise ValueError(
                f"active_projections accounts for {w} orbitals but the model has "
                f"{num_wann}. Pass the meta.json from the SAME request.")
        return atom_of, species_of, shell_of

    # No slot metadata: group orbitals by their Wannier centre. Correct for the
    # API's output, where every orbital sits on its atom.
    if positions is None:
        raise ValueError(
            "need either active_projections (from the response meta.json) or "
            "per-orbital positions to resolve orbitals onto atoms")
    pos = np.asarray(positions, dtype=float)
    sites: List[np.ndarray] = []
    for w in range(num_wann):
        for a, s in enumerate(sites):
            if np.linalg.norm(pos[w] - s) < 1e-6:
                atom_of[w] = a
                break
        else:
            atom_of[w] = len(sites)
            sites.append(pos[w])
    if structure is not None:
        if len(structure) != len(sites):
            raise ValueError(
                f"structure has {len(structure)} atoms but the model's orbitals "
                f"group onto {len(sites)} sites")
        syms = [str(site.specie) for site in structure]
        species_of = [syms[a] for a in atom_of]
    # shells are only inferable per atom if the count matches a known basis
    for a in range(len(sites)):
        idx = np.where(atom_of == a)[0]
        shells = [_shell_of_slot(i) for i in range(len(idx))]
        for k, w in enumerate(idx):
            shell_of[w] = shells[k]
    return atom_of, species_of, shell_of


def _auto_active_projections(model_or_path, num_wann, win=None):
    """Find slot metadata for a model loaded from an API bundle.

    The server writes ``active_projections`` into ``meta.json`` only for the V4
    family, so a V2.0 response carries no slot metadata and species cannot be
    named — every orbital used to land in a single ``"?"`` group. The ``.win``
    returned with every response does carry the atoms and their projections, so
    look for it next to the model file (or take ``win=`` explicitly).
    """
    from .orbitals import active_projections_from_win

    if win is not None:
        return active_projections_from_win(str(win), num_wann=num_wann)
    if not isinstance(model_or_path, (str, Path)):
        return None
    d = Path(model_or_path).parent
    meta = d / "meta.json"
    if meta.is_file():
        try:
            import json
            ap = json.loads(meta.read_text()).get("active_projections")
            if ap:
                return ap
        except Exception:
            pass                                    # fall through to the .win
    for cand in ("input.win", Path(model_or_path).with_suffix(".win").name):
        f = d / cand
        if f.is_file():
            try:
                return active_projections_from_win(str(f), num_wann=num_wann)
            except Exception:
                return None                         # mismatched pair: stay silent
    return None


def orbital_groups(model_or_path, by: str = "species", structure=None,
                   active_projections=None, select=None, win=None) -> OrbitalGroups:
    """Partition the orbitals for a local DOS.

    Parameters
    ----------
    by : one of "species", "atom", "shell", "species-shell", "all"
        What to resolve. ``"all"`` is a single group (i.e. the total DOS).
    structure : pymatgen Structure, optional
        Supplies element symbols when ``active_projections`` is not given.
    active_projections : list, optional
        The per-atom slot listing from the response ``meta.json`` — authoritative,
        and the only way to know which slots are the V4 s'/p' shells.
        When it is not given and the model came from a path, it is looked up
        automatically: ``meta.json`` first, then the bundle's ``.win``.
    win : str, optional
        Path to the ``.win`` the API returned, used to name species and shells
        when ``meta.json`` has no ``active_projections`` (every non-V4 response).
    select : callable, optional
        ``f(atom_index, species, shell) -> bool``; keep only matching orbitals.
        Orbitals that are filtered out are dropped from the partition, so the
        group curves then sum to less than the total DOS.
    """
    from .wannier_wizard import _HSource
    src = _HSource(model_or_path)
    num_wann = src.size
    positions = None
    if src.is_sparse:
        positions = getattr(src.shr, "positions", None)
    elif getattr(src.model, "pos", None) is not None and src.uc is not None:
        positions = np.asarray(src.model.pos) @ np.asarray(src.uc)

    if active_projections is None and structure is None:
        active_projections = _auto_active_projections(model_or_path, num_wann, win)

    atom_of, species_of, shell_of = _per_orbital_labels(
        num_wann, structure=structure, active_projections=active_projections,
        positions=positions)

    if by in ("species", "species-shell") and not any(species_of):
        raise ValueError(
            "cannot resolve element symbols for this model, so grouping by species "
            "would put every orbital in one '?' group. The API writes "
            "active_projections into meta.json only for V4 responses; for any other "
            "model pass the .win it returned — local_dos(..., win='input.win') — or "
            "structure=<pymatgen Structure>. by='atom' and by='shell' work without "
            "either.")

    keys: List[str] = []
    for w in range(num_wann):
        if by == "species":
            keys.append(species_of[w] or "?")
        elif by == "atom":
            keys.append(f"{species_of[w] or 'atom'}{atom_of[w]}")
        elif by == "shell":
            keys.append(shell_of[w] or "?")
        elif by == "species-shell":
            keys.append(f"{species_of[w] or '?'} {shell_of[w] or '?'}")
        elif by == "all":
            keys.append("total")
        else:
            raise ValueError(
                f"by must be 'species', 'atom', 'shell', 'species-shell' or 'all'; got {by!r}")

    members: Dict[str, List[int]] = {}
    for w, key in enumerate(keys):
        if select is not None and not select(int(atom_of[w]), species_of[w], shell_of[w]):
            continue
        members.setdefault(key, []).append(w)
    return OrbitalGroups(
        members={k: np.asarray(v, dtype=int) for k, v in members.items()},
        num_wann=num_wann, atom_of=atom_of, species_of=species_of,
        shell_of=shell_of,
        positions=None if positions is None else np.asarray(positions, dtype=float),
    )


@dataclass
class LocalDOSResult:
    energies: np.ndarray
    ldos: Dict[str, np.ndarray]          # states/eV/cell per group
    total: np.ndarray
    groups: OrbitalGroups
    method: str
    figure: object = field(default=None, repr=False)

    def as_dict(self) -> dict:
        return {"energies": self.energies, "total": self.total,
                **{f"ldos_{k}": v for k, v in self.ldos.items()}}


def _k_mesh(k_mesh) -> np.ndarray:
    nx, ny, nz = (int(x) for x in k_mesh)
    return np.stack(np.meshgrid(np.arange(nx) / nx, np.arange(ny) / ny,
                                np.arange(nz) / nz, indexing="ij"), -1).reshape(-1, 3)


def local_dos(model_or_path, by: str = "species", energies=(-6.0, 6.0),
              k_mesh=(4, 4, 4), n_energies: int = 1200, sigma: Optional[float] = None,
              method: str = "auto", exact_max_orbitals: int = 4000,
              structure=None, active_projections=None, win=None,
              groups: Optional[OrbitalGroups] = None,
              NC: int = 2048, NV: int = 8, resolution: Optional[float] = None,
              select=None, smearing: str = "auto",
              verbose: bool = True, plot: bool = True) -> LocalDOSResult:
    """Group-resolved density of states, in states/eV per cell.

    The group curves sum to the total DOS (unless ``select`` drops orbitals), and
    the total integrates to ``num_wann`` over the full spectrum — ``verbose``
    prints that check.

    ``smearing`` applies to the exact engine and matches
    :class:`~tailwater.BulkDOS`: ``"tetrahedron"`` (the default, via ``"auto"``)
    integrates each group over the mesh tetrahedra weighted by its share of the
    eigenvector at the four corners, which keeps a gap empty and needs no width;
    ``"gaussian"`` smears instead, and is selected automatically if you pass
    ``sigma`` or ``resolution``.
    """
    from .wannier_wizard import (_HSource, _kpm_1d, _dos_reconstruct, spectral_bounds,
                                 _broaden_grid, _deposit, _broaden_hist, tetrahedron_dos)
    src = _HSource(model_or_path)
    if groups is None:
        groups = orbital_groups(model_or_path, by=by, structure=structure,
                                active_projections=active_projections, select=select,
                                win=win)
    if method == "auto":
        method = "exact" if src.size <= exact_max_orbitals else "kpm"
    ks = _k_mesh(k_mesh)
    E = np.linspace(float(energies[0]), float(energies[1]), int(n_energies))
    out = {k: np.zeros_like(E) for k in groups.members}

    if method == "exact":
        mesh = tuple(int(x) for x in k_mesh)
        mode = smearing
        if mode == "auto":
            mode = "gaussian" if (sigma or resolution) else "tetrahedron"
            if mode == "tetrahedron" and min(mesh) < 2:
                if verbose:
                    print(f"[local_dos] k_mesh {mesh} has a direction with one point — "
                          f"falling back to Gaussian smearing.")
                mode = "gaussian"
        keys = list(groups.members)

        if mode == "tetrahedron":
            nb = src.size
            ev = np.empty((len(ks), nb))
            wt = np.empty((len(ks), nb, len(keys)))
            for i, k in enumerate(ks):
                w, v = np.linalg.eigh(src.hk(k, dense=True))
                p = np.abs(v) ** 2                    # [orbital, band]
                ev[i] = w
                for gi, key in enumerate(keys):
                    wt[i, :, gi] = p[groups.members[key]].sum(axis=0)
            d = tetrahedron_dos(ev.reshape(mesh + (nb,)), E,
                                weights=wt.reshape(mesh + (nb, len(keys))),
                                lattice=src.uc)
            for gi, key in enumerate(keys):
                out[key] = d[:, gi]
        else:
            sig = sigma or resolution or 0.05
            # Deposit the band weights on a shared fine grid and convolve once
            # per group at the end, rather than evaluating a Gaussian per
            # (E, band, k).
            lo, dE, centres = _broaden_grid(E, sig)
            acc = {key: np.zeros(centres.size) for key in keys}
            for k in ks:
                w, v = np.linalg.eigh(src.hk(k, dense=True))
                wt = np.abs(v) ** 2                   # [orbital, band]
                for key, idx in groups.members.items():
                    _deposit(acc[key], w, wt[idx].sum(axis=0), lo, dE)
            for key in out:
                out[key] = _broaden_hist(acc[key] / len(ks), dE, centres, E, sig)
    elif method == "kpm":
        import scipy.sparse as sp
        a, b, lo, hi = spectral_bounds(src, ks)
        nc = NC if not resolution else int(max(64, 2 * np.ceil(np.pi * a / resolution / 2)))
        mu = {key: np.zeros(nc) for key in groups.members}
        for k in ks:
            H = src.hk(k, dense=False).tocsr()
            Hs = (H - b * sp.identity(H.shape[0], dtype=H.dtype, format="csr")) / a
            for key, idx in groups.members.items():
                # Probes supported ONLY on this group: <v|T_n(H)|v> then estimates
                # Tr(P_group T_n(H)), i.e. the projected spectral density.
                rng = np.random.default_rng(abs(hash(key)) % (2 ** 31))
                psi = np.zeros((src.size, NV), dtype=np.complex128)
                psi[idx] = np.exp(2j * np.pi * rng.random((len(idx), NV)))
                mu[key] += _kpm_1d(Hs, NC=nc, NR=NV, psi_in=psi, avg_output=True)
        for key in groups.members:
            Ek, d = _dos_reconstruct(mu[key] / len(ks), a, E_range=(E[0], E[-1]),
                                     N_tilde=len(E) - 1, NC=nc, center=b)
            out[key] = np.interp(E, Ek, np.nan_to_num(d, nan=0.0))
    else:
        raise ValueError(f"method must be 'auto', 'exact' or 'kpm'; got {method!r}")

    total = np.sum(list(out.values()), axis=0)
    if verbose:
        print(f"[local_dos] {method}: {len(groups.members)} groups "
              f"({', '.join(groups.labels[:6])}{' ...' if len(groups.labels) > 6 else ''}) | "
              f"integral over the window {trapezoid(total, E):.3f} states "
              f"(num_wann {groups.num_wann})")

    fig = None
    if plot:
        fig = _plot_curves(E, out, total)
    return LocalDOSResult(energies=E, ldos=out, total=total, groups=groups,
                          method=method, figure=fig)


def _plot_curves(E, out, total):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(E, total, color="0.25", lw=2.0, label="total", zorder=3)
    for key, d in sorted(out.items(), key=lambda kv: -kv[1].max()):
        ax.fill_between(E, d, alpha=.35, label=key)
    ax.axvline(0, ls="--", color="k", lw=.8)
    ax.set_xlabel("E − reference (eV)")
    ax.set_ylabel("DOS (states/eV/cell)")
    ax.set_xlim(E[0], E[-1])
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    plt.close(fig)
    return fig


def orbital_weights(model_or_path, energy: float = 0.0, width: float = 0.1,
                    k_mesh=(4, 4, 4), method: str = "auto",
                    exact_max_orbitals: int = 4000, which: Optional[Sequence[int]] = None,
                    NC: int = 2048, verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Per-ORBITAL spectral weight in a window around ``energy``.

    Returns ``(weights[num_wann], positions[num_wann, 3])`` in states/eV per cell;
    the weights sum to the total DOS at that energy. This is the quantity the
    spatial pictures are built from — resolved on individual Wannier functions
    rather than averaged onto their atom.

    ``method="exact"`` gets every orbital from one diagonalisation per k.
    ``method="kpm"`` uses a **delta probe** on each requested orbital, which is
    deterministic (no stochastic-trace noise) but costs one Chebyshev recursion
    per orbital — so pass ``which=`` to restrict it to the orbitals you care
    about (a region, a species) rather than all of them.
    """
    from .wannier_wizard import _HSource, _kpm_1d, _dos_reconstruct, spectral_bounds
    src = _HSource(model_or_path)
    n = src.size
    positions = None
    if src.is_sparse:
        positions = getattr(src.shr, "positions", None)
    elif getattr(src.model, "pos", None) is not None and src.uc is not None:
        positions = np.asarray(src.model.pos) @ np.asarray(src.uc)
    positions = np.zeros((n, 3)) if positions is None else np.asarray(positions, dtype=float)

    if method == "auto":
        method = "exact" if n <= exact_max_orbitals else "kpm"
    ks = _k_mesh(k_mesh)
    w = np.zeros(n)

    if method == "exact":
        for k in ks:
            ev, evec = np.linalg.eigh(src.hk(k, dense=True))
            g = np.exp(-0.5 * ((energy - ev) / width) ** 2) / (width * np.sqrt(2 * np.pi))
            w += (np.abs(evec) ** 2) @ g                  # [orbital]
        w /= len(ks)
    elif method == "kpm":
        import scipy.sparse as sp
        idx = np.arange(n) if which is None else np.asarray(which, dtype=int)
        if verbose and idx.size > 256:
            print(f"[orbital_weights] kpm with delta probes on {idx.size} orbitals — one "
                  f"recursion each. Pass which= to restrict this.")
        a, b, lo, hi = spectral_bounds(src, ks)
        nc = int(max(64, 2 * np.ceil(np.pi * a / width / 2)))
        nc = min(nc, NC * 8)
        for k in ks:
            H = src.hk(k, dense=False).tocsr()
            Hs = (H - b * sp.identity(H.shape[0], dtype=H.dtype, format="csr")) / a
            psi = np.zeros((n, idx.size), dtype=np.complex128)
            psi[idx, np.arange(idx.size)] = 1.0           # delta probes, exact traces
            mu = _kpm_1d(Hs, NC=nc, NR=idx.size, psi_in=psi, avg_output=False)
            for j, g in enumerate(idx):
                E_g, d_g = _dos_reconstruct(np.real(mu[j]), a, E_range=(energy - 6 * width,
                                                                       energy + 6 * width),
                                            N_tilde=240, NC=nc, center=b)
                w[g] += float(np.interp(energy, E_g, np.nan_to_num(d_g, nan=0.0)))
        w /= len(ks)
    else:
        raise ValueError(f"method must be 'auto', 'exact' or 'kpm'; got {method!r}")

    if verbose:
        print(f"[orbital_weights] {method}: E = {energy:+.3f} eV (+-{width} eV) -> "
              f"{w.sum():.3f} states/eV over {n} orbitals "
              f"(max {w.max():.3f} on orbital {int(np.argmax(w))})")
    return w, positions


@dataclass
class LDOSVolumeResult:
    """LDOS rendered on a real-space grid, rho(r) in states/eV/A^3."""
    grid: np.ndarray                     # [nx, ny, nz]
    origin: np.ndarray                   # [3] cartesian
    cell: np.ndarray                     # [3, 3] grid spanning vectors
    energy: float
    positions: np.ndarray                # [n_atoms, 3]
    species: List[str]
    sigma: float
    figure: object = field(default=None, repr=False)

    def to_cube(self, path: str, comment: str = "") -> str:
        """Gaussian CUBE file — read directly by OVITO, VESTA, VMD, py3Dmol.

        Volumetric data plus the atoms, so a viewer shows the states *and* the
        structure without any further wiring.
        """
        from pymatgen.core.periodic_table import Element
        BOHR = 1.8897259886
        nx, ny, nz = self.grid.shape
        vx, vy, vz = (self.cell[i] / [nx, ny, nz][i] for i in range(3))
        with open(path, "w") as f:
            f.write(f"Tailwater local DOS at E = {self.energy:+.4f} eV "
                    f"(states/eV/Angstrom^3){(' — ' + comment) if comment else ''}\n")
            f.write("OUTER LOOP: X, MIDDLE: Y, INNER: Z\n")
            f.write(f"{len(self.species):5d} {self.origin[0]*BOHR:12.6f} "
                    f"{self.origin[1]*BOHR:12.6f} {self.origin[2]*BOHR:12.6f}\n")
            for n_i, v in ((nx, vx), (ny, vy), (nz, vz)):
                f.write(f"{n_i:5d} {v[0]*BOHR:12.6f} {v[1]*BOHR:12.6f} {v[2]*BOHR:12.6f}\n")
            for s, p in zip(self.species, self.positions):
                try:
                    z = Element(s).Z
                except Exception:
                    z = 0
                f.write(f"{z:5d} {float(z):12.6f} {p[0]*BOHR:12.6f} "
                        f"{p[1]*BOHR:12.6f} {p[2]*BOHR:12.6f}\n")
            flat = self.grid.ravel(order="C")
            for i in range(0, flat.size, 6):
                f.write(" ".join(f"{v:13.5e}" for v in flat[i:i + 6]) + "\n")
        return path


@dataclass
class LDOSMapResult:
    energy: float
    weights: np.ndarray                  # [n_atoms] states/eV at `energy`
    positions: np.ndarray                # [n_atoms, 3] cartesian
    species: List[str]
    figure: object = field(default=None, repr=False)

    def to_xyz(self, path: str, prop: str = "ldos") -> str:
        """Extended XYZ with a per-atom LDOS column — OVITO reads this directly
        (Color coding -> the named particle property)."""
        with open(path, "w") as f:
            f.write(f"{len(self.species)}\n")
            f.write(f'Properties=species:S:1:pos:R:3:{prop}:R:1 '
                    f'energy={self.energy:.6f} units="states/eV"\n')
            for s, p, w in zip(self.species, self.positions, self.weights):
                f.write(f"{s:2s} {p[0]:14.8f} {p[1]:14.8f} {p[2]:14.8f} {w:14.8f}\n")
        return path


def ldos_map(model_or_path, energy: float = 0.0, width: float = 0.1,
             k_mesh=(4, 4, 4), method: str = "auto", exact_max_orbitals: int = 4000,
             structure=None, active_projections=None, win=None, NC: int = 2048, NV: int = 8,
             verbose: bool = True, plot: bool = True) -> LDOSMapResult:
    """Per-ATOM spectral weight in a window around ``energy`` — the spatial picture.

    ``width`` is the Gaussian half-width (eV) of the energy window.
    """
    groups = orbital_groups(model_or_path, by="atom", structure=structure,
                            active_projections=active_projections, win=win)
    res = local_dos(model_or_path, groups=groups, energies=(energy - 6 * width, energy + 6 * width),
                    k_mesh=k_mesh, n_energies=241, sigma=width, method=method,
                    exact_max_orbitals=exact_max_orbitals, NC=NC, NV=NV,
                    verbose=False, plot=False)
    i = int(np.argmin(np.abs(res.energies - energy)))
    labels = list(groups.members)
    weights = np.array([res.ldos[k][i] for k in labels])

    pos, species = [], []
    for k in labels:
        idx = groups.members[k]
        pos.append(groups.positions[idx].mean(axis=0) if groups.positions is not None
                   else np.zeros(3))
        species.append((groups.species_of[idx[0]] if groups.species_of else "X") or "X")
    pos = np.asarray(pos)

    if verbose:
        order = np.argsort(-weights)
        top = ", ".join(f"{labels[i]} {weights[i]:.2f}" for i in order[:4])
        print(f"[ldos_map] E = {energy:+.3f} eV (+-{width} eV): "
              f"{weights.sum():.2f} states/eV total | heaviest: {top}")

    fig = _plot_map(pos, weights, species, energy) if plot else None
    return LDOSMapResult(energy=float(energy), weights=weights, positions=pos,
                         species=species, figure=fig)


def ldos_volume(model_or_path, energy: float = 0.0, width: float = 0.1,
                k_mesh=(4, 4, 4), sigma: float = 0.7, ngrid=(48, 48, 48),
                pad: float = 2.0, method: str = "auto", structure=None,
                active_projections=None, win=None, which: Optional[Sequence[int]] = None,
                verbose: bool = True, plot: bool = True) -> LDOSVolumeResult:
    """Render the local DOS as a real-space field.

    Each Wannier function contributes an isotropic Gaussian of width ``sigma``
    (Angstrom) at its centre, weighted by its spectral weight at ``energy``:

        rho(r) = sum_g w_g(E) * G_sigma(r - r_g)

    so ``rho`` integrates to the total DOS at that energy. It is a *rendering* of
    where the states sit, not the true ``|psi(r)|^2`` — the Wannier functions are
    represented by their centres and a chosen width, the same approximation
    :func:`~tailwater.surface_charge_density` makes.

    Write it with :meth:`LDOSVolumeResult.to_cube` and open in OVITO or VESTA;
    the returned ``figure`` is a three-plane slice for a quick look.
    """
    from .wannier_wizard import _HSource
    src_cell = _HSource(model_or_path).uc
    w, orb_pos = orbital_weights(model_or_path, energy=energy, width=width,
                                 k_mesh=k_mesh, method=method, which=which,
                                 verbose=False)
    groups = orbital_groups(model_or_path, by="atom", structure=structure,
                            active_projections=active_projections, win=win)
    atom_pos, species = [], []
    for key, idx in groups.members.items():
        atom_pos.append(groups.positions[idx].mean(axis=0) if groups.positions is not None
                        else np.zeros(3))
        species.append((groups.species_of[idx[0]] if groups.species_of else "X") or "X")
    atom_pos = np.asarray(atom_pos)

    nx, ny, nz = (int(v) for v in (ngrid if np.iterable(ngrid) else (ngrid,) * 3))
    norm = (sigma * np.sqrt(2 * np.pi)) ** 3
    cut = 4.0 * sigma
    keep = w > (w.max() * 1e-6 if w.max() > 0 else np.inf)
    lattice = None if src_cell is None else np.asarray(src_cell, dtype=float)

    if lattice is not None and np.abs(np.linalg.det(lattice)) > 1e-6:
        # PERIODIC: grid one unit cell in fractional coordinates and wrap every
        # Gaussian through the 27 nearest images. The physical field is periodic,
        # so integrating over one cell then returns the full sum of weights —
        # a padded bounding box instead loses the tails that cross its faces.
        fx, fy, fz = (np.arange(n_i) / n_i for n_i in (nx, ny, nz))
        F = np.stack(np.meshgrid(fx, fy, fz, indexing="ij"), axis=-1)      # [nx,ny,nz,3]
        R = F @ lattice                                                     # cartesian
        shifts = np.array([[i, j, k] for i in (-1, 0, 1)
                           for j in (-1, 0, 1) for k in (-1, 0, 1)]) @ lattice
        rho = np.zeros((nx, ny, nz))
        for c, wt in zip(orb_pos[keep], w[keep]):
            # SUM over images, not nearest-image: the periodic field is
            # sum_T G(r - c - T), and keeping only the closest image discards
            # the neighbouring tails (measured: 0.7% of the weight).
            acc = np.zeros((nx, ny, nz))
            for T in shifts:
                d2 = ((R - (c + T)) ** 2).sum(axis=-1)
                np.add(acc, np.exp(-0.5 * d2 / sigma ** 2), out=acc,
                       where=d2 < (cut ** 2))
            rho += wt * acc / norm
        origin = np.zeros(3)
        cell = lattice
        dV = abs(np.linalg.det(lattice)) / (nx * ny * nz)
        box = "one unit cell (periodic)"
    else:
        lo = orb_pos.min(axis=0) - max(pad, cut)
        hi = orb_pos.max(axis=0) + max(pad, cut)
        span = np.maximum(hi - lo, 1e-3)
        xs, ys, zs = (np.linspace(lo[i], lo[i] + span[i], (nx, ny, nz)[i]) for i in range(3))
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        rho = np.zeros_like(X)
        for c, wt in zip(orb_pos[keep], w[keep]):
            # only touch the box within 4 sigma of this centre
            i0, i1 = np.searchsorted(xs, [c[0] - cut, c[0] + cut])
            j0, j1 = np.searchsorted(ys, [c[1] - cut, c[1] + cut])
            k0, k1 = np.searchsorted(zs, [c[2] - cut, c[2] + cut])
            if i0 >= i1 or j0 >= j1 or k0 >= k1:
                continue
            sl = (slice(i0, i1), slice(j0, j1), slice(k0, k1))
            d2 = ((X[sl] - c[0]) ** 2 + (Y[sl] - c[1]) ** 2 + (Z[sl] - c[2]) ** 2)
            rho[sl] += wt * np.exp(-0.5 * d2 / sigma ** 2) / norm
        origin, cell = lo, np.diag(span)
        dV = np.prod([span[i] / (nx, ny, nz)[i] for i in range(3)])
        box = f"bounding box {span[0]:.1f}x{span[1]:.1f}x{span[2]:.1f} A"

    if verbose:
        print(f"[ldos_volume] E = {energy:+.3f} eV | grid {nx}x{ny}x{nz} over {box} | "
              f"integral {rho.sum() * dV:.3f} vs sum of orbital weights {w.sum():.3f} states/eV")
    fig = (_plot_slices(rho, origin, cell, atom_pos, species, energy,
                        lattice is not None) if plot else None)
    return LDOSVolumeResult(grid=rho, origin=origin, cell=cell, energy=float(energy),
                            positions=atom_pos, species=species, sigma=sigma, figure=fig)


def _plot_slices(rho, origin, cell, atom_pos, species, energy, periodic):
    """Three maximum-intensity projections with the atoms overlaid.

    For a skewed (non-orthogonal) cell the grid axes ARE the lattice vectors, so
    the panels are drawn in fractional coordinates — labelling them in Angstrom
    would put the atoms in the wrong place. The cube export carries the true
    voxel vectors, so OVITO/VESTA render the real geometry.
    """
    import matplotlib.pyplot as plt
    cell = np.asarray(cell, dtype=float)
    orthogonal = np.allclose(cell, np.diag(np.diag(cell)), atol=1e-6)
    if orthogonal:
        lengths = np.diag(cell)
        coords = np.asarray(atom_pos) - np.asarray(origin)
        unit, names = "Å", ("x", "y", "z")
    else:
        # fractional along a1/a2/a3, wrapped into [0, 1)
        coords = np.linalg.solve(cell.T, (np.asarray(atom_pos) - np.asarray(origin)).T).T % 1.0
        lengths = np.ones(3)
        unit, names = "frac", ("a₁", "a₂", "a₃")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    planes = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]
    vmax = rho.max() if rho.max() > 0 else 1.0
    for ax, (a0, a1, proj) in zip(axes, planes):
        img = rho.max(axis=proj)
        ax.imshow(img.T, origin="lower", cmap="inferno", vmin=0, vmax=vmax,
                  extent=[0, lengths[a0], 0, lengths[a1]], aspect="equal")
        ax.scatter(coords[:, a0], coords[:, a1], s=26, facecolors="none",
                   edgecolors="w", linewidths=.9)
        for p, s in zip(coords, species):
            ax.text(p[a0], p[a1], f" {s}", color="w", fontsize=7, va="center")
        ax.set_xlabel(f"{names[a0]} ({unit})"); ax.set_ylabel(f"{names[a1]} ({unit})")
    axes[1].set_title(f"Local DOS at E = {energy:+.3f} eV  (max-intensity projections, "
                      f"states/eV/Å³{'; skewed cell → fractional axes' if not orthogonal else ''})")
    fig.tight_layout()
    plt.close(fig)
    return fig


def ldos_sweep(model_or_path, energies: Sequence[float], width: float = 0.1,
               k_mesh=(4, 4, 4), method: str = "auto", structure=None,
               active_projections=None, verbose: bool = True):
    """Per-atom LDOS maps across several energies — one panel each.

    Returns ``(results, figure)``: the individual :class:`LDOSMapResult` objects
    and a shared-colour-scale panel so the energies are comparable by eye.
    """
    import matplotlib.pyplot as plt
    res = [ldos_map(model_or_path, energy=float(e), width=width, k_mesh=k_mesh,
                    method=method, structure=structure,
                    active_projections=active_projections, verbose=False, plot=False)
           for e in energies]
    vmax = max(r.weights.max() for r in res) or 1.0
    n = len(res)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.8), squeeze=False)
    for ax, r in zip(axes[0], res):
        sc = ax.scatter(r.positions[:, 0], r.positions[:, 1], c=r.weights,
                        s=40 + 360 * (r.weights / vmax), cmap="inferno",
                        vmin=0, vmax=vmax, edgecolors="k", linewidths=.4)
        ax.set_title(f"E = {r.energy:+.2f} eV\n{r.weights.sum():.2f} states/eV", fontsize=9)
        ax.set_xlabel("x (Å)"); ax.set_aspect("equal")
    axes[0][0].set_ylabel("y (Å)")
    fig.colorbar(sc, ax=axes[0].tolist(), shrink=.85, label="LDOS (states/eV)")
    plt.close(fig)
    if verbose:
        for r in res:
            print(f"  E {r.energy:+.3f} eV -> {r.weights.sum():7.3f} states/eV "
                  f"| max on {r.species[int(np.argmax(r.weights))]}"
                  f"{int(np.argmax(r.weights))} = {r.weights.max():.3f}")
    return res, fig


def _plot_map(pos, weights, species, energy):
    """Matplotlib fallback: atoms in 3D, size and colour by local weight."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7.5, 6))
    ax = fig.add_subplot(111, projection="3d")
    w = np.asarray(weights, dtype=float)
    scale = w / w.max() if w.max() > 0 else np.zeros_like(w)
    sc = ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=w, s=60 + 540 * scale,
                    cmap="inferno", depthshade=False, edgecolors="k", linewidths=.4)
    for p, s in zip(pos, species):
        ax.text(p[0], p[1], p[2], f"  {s}", fontsize=7, color="0.3")
    fig.colorbar(sc, ax=ax, shrink=.7, label="LDOS (states/eV)")
    ax.set_xlabel("x (Å)"); ax.set_ylabel("y (Å)"); ax.set_zlabel("z (Å)")
    ax.set_title(f"Local DOS at E = {energy:+.3f} eV")
    fig.tight_layout()
    plt.close(fig)
    return fig
