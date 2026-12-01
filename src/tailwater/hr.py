"""One way in for every Hamiltonian, plus the batched H(k) / eigensolver / orbital-basis tools all modules share.

    hr = as_hr("wannier90_hr.npz")            # or .hdf5, _hr.dat, tbmodels.Model, SparseHR
    E = eig(hr, kpts)                         # (K, nw), chunked; device="cuda" uses torch
    E, W = eig_weights(hr, kpts, orbital_groups(hr, "element", structure=atoms))

Energies are on the Tailwater zero (E_F for metals, VBM for gapped systems).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .conventions import SHELL_OF_SLOT, SHELL_ORDER, kmesh

__all__ = ["as_hr", "HkBatch", "eig", "eig_weights", "fat_weights", "basis_of", "orbital_table",
           "orbital_groups", "default_electrons", "memory_chunk"]


# ------------------------------------------------------------------ resolver
def as_hr(src, cell=None):
    """Return a :class:`~tailwater.SparseHR` for any supported input.

    Accepts a ``SparseHR``; a path to a sparse ``.npz``, a tbmodels ``.hdf5`` or a Wannier90 ``_hr.dat``
    (``cell`` needed for ``_hr.dat`` geometry); a ``tbmodels.Model``; or an object with a ``.hr`` attribute
    (``tailwater.Material``). Dense inputs are converted once (O(num_wann^2 * num_R))."""
    from .sparse import SparseHR
    if isinstance(src, SparseHR):
        return src
    if hasattr(src, "hr") and isinstance(getattr(src, "hr"), SparseHR):
        return src.hr
    if isinstance(src, (str, os.PathLike)):
        p = str(src)
        if p.endswith(".npz"):
            hr = SparseHR.load(p)
            if hr.basis is None:
                b = _basis_from_folder(Path(p).parent, hr.num_wann)
                if b is not None:
                    hr.basis = b
            return hr
        import tbmodels
        if p.endswith((".hdf5", ".h5")):
            m = tbmodels.Model.from_hdf5_file(p)
        elif p.endswith(".dat"):
            m = tbmodels.Model.from_wannier_files(hr_file=p) if cell is None else \
                tbmodels.Model.from_wannier_files(hr_file=p, uc=np.asarray(cell, float))
        else:
            raise ValueError(f"Unrecognised Hamiltonian file: {p!r} (expected .npz, .hdf5 or _hr.dat)")
        return _from_tbmodels(m)
    try:
        import tbmodels
        if isinstance(src, tbmodels.Model):
            return _from_tbmodels(src)
    except ImportError:
        pass
    raise TypeError(f"Cannot interpret {type(src).__name__} as a Hamiltonian.")


def _from_tbmodels(m):
    """tbmodels.Model -> SparseHR (forward-only hops, on-site split out, Cartesian positions)."""
    from .sparse import SparseHR
    nw = int(m.size)
    rows, cols, Rs, vals = [], [], [], []
    on_site = np.zeros(nw)
    for R, mat in m.hop.items():
        M = np.asarray(mat.toarray() if hasattr(mat, "toarray") else mat, complex)
        R = tuple(int(x) for x in R)
        if R == (0, 0, 0):
            # tbmodels stores R=0 as M with H = M + M^dag; on-site real part sits on the diagonal of M + M^dag
            on_site = np.real(np.diag(M + M.conj().T)).copy()
            M = np.triu(M, 1) + np.tril(M, -1)
        i, j = np.nonzero(np.abs(M) > 0)
        rows.append(i)
        cols.append(j)
        Rs.append(np.tile(R, (len(i), 1)))
        vals.append(M[i, j])
    uc = np.asarray(m.uc, float) if m.uc is not None else None
    pos = np.asarray(m.pos, float)
    cart = pos @ uc if uc is not None else pos
    cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)   # noqa: E731
    return SparseHR(nw, on_site, cat(rows, 0).astype(np.int64), cat(cols, 0).astype(np.int64),
                    cat(Rs, (0, 3)).astype(np.int64), cat(vals, 0).astype(complex), cell=uc, positions=cart)


# ------------------------------------------------------------------ batched H(k) and eigensolves
def memory_chunk(nw, budget_mb=None, per_k_mats=3):
    """How many k-points of (nw x nw) complex matrices fit in ``budget_mb`` (default: 1/8 of free RAM,
    capped at 2 GB). ``per_k_mats`` counts H plus eigenvector work arrays."""
    if budget_mb is None:
        try:
            import psutil
            budget_mb = min(2048.0, psutil.virtual_memory().available / 8 / 2 ** 20)
        except Exception:
            budget_mb = 320.0
    per_k = 16.0 * nw * nw * per_k_mats / 2 ** 20
    return max(1, int(budget_mb // max(per_k, 1e-9)))


class HkBatch:
    """Dense H(k) for many k at once: ``H = on_site + sum_hops e^{2 pi i k.R} t + h.c.`` (convention 2)."""

    def __init__(self, hr):
        import scipy.sparse as sp
        self.hr, nw = hr, int(hr.num_wann)
        self.nw = nw
        flat = hr.rows * nw + hr.cols
        self.B = sp.csr_matrix((np.ones(len(flat)), (np.arange(len(flat)), flat)), shape=(len(flat), nw * nw))
        self.Rs = hr.Rs.astype(float)

    def __call__(self, kf):
        kf = np.atleast_2d(np.asarray(kf, float))
        ph = np.exp(2j * np.pi * (kf @ self.Rs.T)) * self.hr.vals[None, :]
        H = (self.B.T @ ph.T).T.reshape(len(kf), self.nw, self.nw)
        H = H + np.conj(np.swapaxes(H, 1, 2))
        H[:, np.arange(self.nw), np.arange(self.nw)] += self.hr.on_site[None, :]
        return H


def eig(hr, kf, vectors=False, device="cpu", chunk=None, hk=None, budget_mb=None):
    """Sorted eigenvalues (K, nw) [and eigenvectors (K, nw, nw), columns] at fractional ``kf``.

    Chunked so that at most ``budget_mb`` of matrices exist at once. ``device``: "cpu" (numpy), "cuda" or "mps"
    (torch). "auto" picks cuda when available."""
    hr = as_hr(hr)
    hk = hk or HkBatch(hr)
    kf = np.atleast_2d(np.asarray(kf, float))
    nw = hk.nw
    chunk = chunk or memory_chunk(nw, budget_mb, 3 if vectors else 2)
    if device == "auto":
        device = _auto_device()
    E, V = [], []
    for s in range(0, len(kf), chunk):
        H = hk(kf[s:s + chunk])
        if device in ("cuda", "mps"):
            import torch
            t = torch.as_tensor(H, device=device)
            if vectors:
                e, v = torch.linalg.eigh(t)
                E.append(e.cpu().numpy())
                V.append(v.cpu().numpy())
            else:
                E.append(torch.linalg.eigvalsh(t).cpu().numpy())
        elif vectors:
            e, v = np.linalg.eigh(H)
            E.append(e)
            V.append(v)
        else:
            E.append(np.linalg.eigvalsh(H))
    E = np.concatenate(E) if E else np.zeros((0, nw))
    return (E, np.concatenate(V)) if vectors else E


def _auto_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def fat_weights(V, grp):
    """V: (K, nw, nb) eigenvectors (columns); returns (G, K, nb) weights; summing over a complete set of groups
    gives 1 for every state (orthonormal Wannier basis)."""
    P = np.abs(V) ** 2
    return np.stack([P[:, idx, :].sum(1) for _, idx in grp])


def eig_weights(hr, kf, grp, device="cpu", budget_mb=None):
    """Eigenvalues (K, nw) and group weights (G, K, nw), chunk by chunk so eigenvectors never pile up."""
    hr = as_hr(hr)
    hk = HkBatch(hr)
    kf = np.atleast_2d(np.asarray(kf, float))
    chunk = memory_chunk(hk.nw, budget_mb, 3)
    Es, Ws = [], []
    for s in range(0, len(kf), chunk):
        e, v = eig(hr, kf[s:s + chunk], vectors=True, device=device, hk=hk, chunk=chunk)
        Es.append(e)
        Ws.append(fat_weights(v, grp))
    return np.concatenate(Es), np.concatenate(Ws, axis=1)


# ------------------------------------------------------------------ orbital basis
def _basis_from_folder(d: Path, num_wann: int, symbols: Optional[Sequence[str]] = None):
    meta = d / "meta.json"
    if meta.exists():
        try:
            ap = json.loads(meta.read_text()).get("active_projections")
            if ap and sum(len(b["slots"]) for b in ap) == num_wann:
                return ap
        except Exception:
            pass
    from .orbitals import active_projections_from_win
    for win in [d / "input.win", *sorted(d.glob("*.win"))]:
        if win.exists():
            for enlarged in (False, True):
                try:
                    return active_projections_from_win(str(win), num_wann=num_wann, enlarged=enlarged)
                except Exception:
                    continue
    return None


def basis_of(hr, structure=None, folder=None) -> List[dict]:
    """``[{element, slots}]`` per atom in H(R) orbital order.

    Order of preference: ``hr.basis``; ``meta.json`` / ``input.win`` in ``folder`` (the API output folder); the
    default Tailwater projections of ``structure`` (26-slot basis tried after the 18-slot one), accepted only if
    the orbital count matches."""
    hr = as_hr(hr)
    if getattr(hr, "basis", None):
        return hr.basis
    if folder is not None:
        b = _basis_from_folder(Path(folder), hr.num_wann)
        if b is not None:
            return b
    if structure is not None:
        from .orbitals import _pos, default_projections_for_element
        syms = _symbols(structure)
        for enlarged in (False, True):
            b = [dict(element=s, slots=_pos(default_projections_for_element(s, enlarged))) for s in syms]
            if sum(len(x["slots"]) for x in b) == hr.num_wann:
                return b
    raise ValueError("Cannot tell which orbitals each atom carries: pass `structure=` (default Tailwater basis), "
                     "`folder=` (API output with meta.json / input.win), or set `hr.basis`.")


def _symbols(structure):
    if hasattr(structure, "get_chemical_symbols"):
        return list(structure.get_chemical_symbols())
    return [str(s.specie.symbol) for s in structure]


def orbital_table(basis) -> List[Tuple[int, str, str]]:
    """Per orbital: (atom index, element, shell) from the ``[{element, slots}]`` basis in H(R) order."""
    rows = []
    for a, b in enumerate(basis):
        for s in sorted(b["slots"]):
            rows.append((a, b["element"], SHELL_OF_SLOT[s] if s < len(SHELL_OF_SLOT) else f"slot{s}"))
    return rows


def orbital_groups(hr_or_basis, by="element", atoms: Optional[Sequence[int]] = None, structure=None,
                   folder=None) -> List[Tuple[str, List[int]]]:
    """``[(label, orbital indices)]`` for ``by`` = "element" | "shell" | "element_shell" | "atom" | "atoms".

    "atom" gives one group per atom; "atoms" splits into the atoms listed in ``atoms`` and the rest. A dict
    ``{label: [orbital indices]}`` passed as ``by`` is returned as-is (custom groups)."""
    if isinstance(by, dict) and "by" in by:                 # the desktop app's {"by": ..., "atoms": [...]}
        by, atoms = by["by"], by.get("atoms", atoms)
    if isinstance(by, dict):
        return [(str(k), [int(i) for i in v]) for k, v in by.items()]
    basis = hr_or_basis if isinstance(hr_or_basis, list) else basis_of(hr_or_basis, structure, folder)
    tab = orbital_table(basis)
    if by == "atoms":
        sel = set(int(i) for i in (atoms or []))
        if not sel:
            raise ValueError("by='atoms' needs the selected atom indices in `atoms=`.")
        g = [("selected atoms", [i for i, r in enumerate(tab) if r[0] in sel]),
             ("other atoms", [i for i, r in enumerate(tab) if r[0] not in sel])]
        return [x for x in g if x[1]]
    if by == "atom":
        out = {}
        for i, r in enumerate(tab):
            out.setdefault(r[0], []).append(i)
        return [(f"{basis[a]['element']}{a}", idx) for a, idx in sorted(out.items())]
    keys = {"element": lambda r: r[1], "shell": lambda r: r[2], "element_shell": lambda r: f"{r[1]} {r[2]}"}
    if by not in keys:
        raise ValueError(f"by must be one of element, shell, element_shell, atom, atoms or a dict; got {by!r}")
    out = {}
    for i, r in enumerate(tab):
        out.setdefault(keys[by](r), []).append(i)

    def order(kv):
        last = kv[0].split()[-1]
        return (kv[0].split()[0] if by == "element_shell" else "",
                SHELL_ORDER.index(last) if last in SHELL_ORDER else 9, kv[0])
    return sorted(out.items(), key=order)


def default_electrons(hr, mesh=4, vacuum_axes=(), tol=1e-3) -> int:
    """States at or below E = 0 (the model's E_F / VBM), averaged over a k-mesh and rounded."""
    E = eig(hr, kmesh(mesh, vacuum_axes))
    return int(round(float(np.mean(np.sum(E <= tol, axis=1)))))
