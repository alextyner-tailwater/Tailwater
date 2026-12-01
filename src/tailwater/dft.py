"""DFT side of fine-tuning: write DFT -> Wannier inputs the way the Tailwater training data is made, write
eigenvalue-run inputs, read DFT eigenvalues back (Quantum ESPRESSO / VASP), and build eigenvalue fine-tuning
targets (the Fine-tuning tab).

    write_wannier_inputs("structures/", "dft_runs/", code="qe")          # QE/VASP + wannier90 .win per material
    write_eigenvalue_inputs("structures/", "eig_runs/", code="vasp")      # SCF on a uniform grid, every basis band
    r = read_eigenvalues("eig_runs/Si")                                   # structure, kfrac, eigs on the Tailwater zero
    items = eigenvalue_targets("eig_runs/", client, e_lo=-3, e_hi=3)
    head = finetune_on_dft("eig_runs/", client, num_epochs=40)            # -> checkpoint path

Spin-orbit is always on (Tailwater H is spinful): targets from runs without SOC are skipped.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import _dft_eigs as DE
from . import _dft_inputs as DI
from .structure import to_pymatgen

__all__ = ["wannier_recipe", "write_wannier_inputs", "write_eigenvalue_inputs", "read_eigenvalues", "find_output",
           "align", "kgrid_for", "eigenvalue_targets", "anchor_indices", "finetune_on_dft", "structure_files"]

wannier_recipe = DI.wannier_recipe
find_output = DE.find_output
align = DE.align
kgrid_for = DE.kgrid_for
read_qe_xml = DE.read_qe_xml
read_vasprun = DE.read_vasprun
read_eigenval = DE.read_eigenval

_EXTS = (".cif", ".poscar", ".vasp", ".xsf")


def structure_files(src) -> List[Path]:
    """Structure files under ``src`` (a folder) or the given list of paths."""
    if isinstance(src, (list, tuple)):
        return [Path(x) for x in src]
    src = Path(src).expanduser()
    if src.is_file():
        return [src]
    return [f for f in sorted(src.rglob("*")) if f.is_file()
            and (f.suffix.lower() in _EXTS or f.name.upper() in ("POSCAR", "CONTCAR"))]


def _name(f: Path):
    return f.stem if f.stem.upper() not in ("POSCAR", "CONTCAR") else f.parent.name


def _vacuum_axes_of(structure, vac=5.0):
    f = np.asarray(structure.frac_coords) % 1.0
    out = []
    for i, L in enumerate(structure.lattice.abc):
        x = np.sort(f[:, i])
        gaps = np.diff(np.r_[x, x[0] + 1.0]) * L
        if gaps.max() >= vac:
            out.append(i)
    return out


def write_wannier_inputs(structures, out_dir, code: str = "qe", base_buffer: int = 12, froz_above: float = 0.5,
                         scf_grid=(8, 8, 8), nscf_grid=(8, 8, 8), ecutwfc: float = 60, ecutrho: float = 480,
                         encut: float = 520, pseudo_dir: str = "./pseudo", basis: str = "model") -> List[dict]:
    """One folder per structure with a QE (scf -> nscf -> pw2wannier90) or VASP workflow plus the wannier90 .win:
    spin-orbit, projections in the current model's basis per atom (``basis="model"``: s'/p' added where the model
    has them, see :func:`tailwater.model_projections`; ``basis="standard"``: s/p/d only), num_wann = 2 x orbitals,
    num_bands with the disentanglement buffer,
    frozen window up to E_F + ``froz_above`` (``set_fermi.py`` patches E_F after the SCF). Writes README.md."""
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    mats = []
    for f in structure_files(structures):
        try:
            st = to_pymatgen(f)                             # pymatgen, ASE fallback
        except Exception:
            continue
        name = _name(f)
        nwann, nband, per_atom = DI.wannier_recipe(st, soc=True, base_buffer=base_buffer, basis=basis)
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        seed = name if code == "qe" else "wannier90"
        (d / f"{seed}.win").write_text(DI._win(st, True, nwann, nband, per_atom, list(nscf_grid), froz_above))
        fm = (DI._qe_inputs(st, name, nband, list(scf_grid), list(nscf_grid), float(ecutwfc), float(ecutrho), pseudo_dir)
              if code == "qe" else DI._vasp_inputs(st, nband, list(nscf_grid), float(encut), True))
        for fn, txt in fm.items():
            (d / fn).write_text(txt)
        st.to(filename=str(d / "structure.cif"))
        mats.append(dict(name=name, formula=st.composition.reduced_formula, natoms=len(st), num_wann=nwann,
                         num_bands=nband, basis=DI.basis_summary(per_atom), dir=str(d)))
    if not mats:
        raise ValueError("No structures could be read.")
    (out / "set_fermi.py").write_text(DI.SET_FERMI)
    (out / "README.md").write_text(DI.readme(code, mats, dict(soc=True, base_buffer=base_buffer, froz_above=froz_above)))
    return mats


def write_eigenvalue_inputs(structures, out_dir, code: str = "qe", kgrid=None, kdensity: float = 30.0,
                            ecutwfc: float = 60, ecutrho: float = 480, encut: float = 520,
                            pseudo_dir: str = "./pseudo", extra_bands: int = 0) -> List[dict]:
    """One folder per structure with an SCF on a uniform k-grid that prints every band the Tailwater basis covers
    (fine-tuning targets). Writes README.txt and materials.csv."""
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    mats = []
    for f in structure_files(structures):
        try:
            st = to_pymatgen(f)                             # pymatgen, ASE fallback
        except Exception:
            continue
        name = _name(f)
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        fm, info = DE.make_inputs(st, name, code=code, soc=True, kgrid=None if kgrid is None else list(kgrid),
                                  density=float(kdensity), ecutwfc=float(ecutwfc), ecutrho=float(ecutrho),
                                  encut=float(encut), pseudo_dir=pseudo_dir, extra_bands=int(extra_bands),
                                  vacuum_axes=_vacuum_axes_of(st))
        for fn, txt in fm.items():
            (d / fn).write_text(txt)
        st.to(filename=str(d / "structure.cif"))
        mats.append(dict(name=name, formula=st.composition.reduced_formula, natoms=len(st), nbnd=info["nbnd"],
                         kgrid="x".join(map(str, info["kgrid"])), dir=str(d)))
    if not mats:
        raise ValueError("No structures could be read.")
    (out / "README.txt").write_text(DE.readme(code, mats, dict(soc=True)))
    with open(out / "materials.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "formula", "natoms", "nbnd", "kgrid"])
        for m in mats:
            w.writerow([m[k] for k in ("name", "formula", "natoms", "nbnd", "kgrid")])
    return mats


def read_eigenvalues(folder) -> dict:
    """A DFT run folder -> dict(structure, kfrac, eigs [nk, nb] on the Tailwater zero, reference "VBM" | "E_F",
    gap_eV, code, spin, nk). Reads vasprun.xml, a pw.x XML, or EIGENVAL (+ POSCAR/OUTCAR)."""
    return DE.read_folder(Path(folder).expanduser())


def anchor_indices(r: dict, Er, e_lo: float, e_hi: float, width=None):
    """For each k, the model band index of every DFT eigenvalue in [e_lo, e_hi], anchored at the gap:
    model index = DFT index - n_DFT(k) + n_model(k) (n = states below mid-gap / E_F); -1 where the model has none.
    ``width`` pads to a (nk, width) torch LongTensor; None returns a list of arrays."""
    E = r["eigs"]
    thr = 0.5 * r["gap_eV"] if r.get("reference") == "VBM" and r.get("gap_eV") else 0.0
    nD = (E <= thr).sum(1)
    nM = (np.asarray(Er) <= thr).sum(1)
    nw = np.asarray(Er).shape[1]
    out = []
    for k in range(len(E)):
        i0 = int((E[k] < e_lo).sum())
        n = int(((E[k] >= e_lo) & (E[k] <= e_hi)).sum())
        mi = i0 + np.arange(n) - int(nD[k]) + int(nM[k])
        mi[(mi < 0) | (mi >= nw)] = -1
        out.append(mi)
    if width is None:
        return out
    import torch
    t = torch.full((len(E), max(1, int(width))), -1, dtype=torch.long)
    for k, mi in enumerate(out):
        t[k, :len(mi)] = torch.as_tensor(mi[:t.shape[1]], dtype=torch.long)
    return t


def _material_folders(root: Path):
    subs = [x for x in sorted(root.iterdir()) if x.is_dir() and DE.find_output(x)[0]]
    if not subs and DE.find_output(root)[0]:
        subs = [root]
    return subs


def eigenvalue_targets(root, client=None, e_lo: float = -3.0, e_hi: float = 3.0, cache_dir=None, log=None):
    """Fine-tuning items (``[{gdata, name}]`` for ``finetune_heads_multi(loss_mode="eig_only")``) from a folder of
    DFT runs. Embeddings come from the API (one credit per structure, cached in ``cache_dir``); the raw model H is
    used to anchor DFT bands to model bands at the gap. Returns ``(items, rows)``."""
    import torch
    from .api import Client
    from .client import tw_api_call
    from .subspace_utils import make_eigenvalue_only_data
    log = log or print
    client = client or Client()
    root = Path(root).expanduser()
    subs = _material_folders(root)
    if not subs:
        raise ValueError(f"No DFT outputs under {root}: each material folder needs a vasprun.xml, a pw.x XML or an "
                         "EIGENVAL with its POSCAR.")
    store = Path(cache_dir).expanduser() if cache_dir else client.cache_dir.parent / "embeddings"
    items, rows = [], []
    for sd in subs:
        try:
            r = DE.read_folder(sd)
        except Exception as e:
            log(f"  [skip] {sd.name}: {type(e).__name__}: {e}")
            continue
        if r["spin"] != "noncollinear":
            log(f"  [skip] {sd.name}: no spin-orbit coupling in this {r['code']} run ({r['spin']})")
            continue
        st = r["structure"]
        key = hashlib.sha256(json.dumps(dict(lat=np.round(st.lattice.matrix, 6).tolist(),
                                             frac=np.round(st.frac_coords % 1.0, 6).tolist(),
                                             sp=[s.specie.symbol for s in st], m=client.model,
                                             api=client.api_url, s1=1)).encode()).hexdigest()[:16]   # s1: carries the long-range shift
        emb = store / key / "embeddings.pt"
        if not emb.exists():
            emb.parent.mkdir(parents=True, exist_ok=True)
            client._require_credentials()
            # embeddings with the built-in long-range shift inside: the heads are fitted to DFT with that shift in
            # the loop, i.e. against the same H the API serves for the fine-tuned head
            from .stage1_layer import fetch_embeddings_with_stage1
            fetch_embeddings_with_stage1(st, client.user, client.password, str(emb), api_url=client.api_url,
                                         model=client.model)
        pkg = torch.load(str(emb), map_location="cpu", weights_only=False)
        g = pkg["data"]
        from .stage1_layer import resolve_stage1
        resolve_stage1(g, "auto", str(emb), atoms=pkg.get("atoms"), LM=pkg.get("LM"), payload=pkg, verbose=False)
        LM = np.asarray(pkg.get("LM"), float)
        if LM.shape == (3, 3) and not np.allclose(LM, st.lattice.matrix, atol=1e-4):
            log(f"  [skip] {sd.name}: the model's cell differs from the DFT cell")
            continue
        make_eigenvalue_only_data(g, r["kfrac"], list(r["eigs"]), e_lo, e_hi)
        hr = client.compute(st)
        Er = hr.eig(r["kfrac"])
        g.target_model_idx = anchor_indices(r, Er, e_lo, e_hi, g.target_eigs_mask.shape[1])
        n_in = int(g.target_eigs_mask.sum())
        if n_in == 0:
            log(f"  [skip] {sd.name}: no DFT eigenvalue inside [{e_lo:+.1f}, {e_hi:+.1f}] eV")
            continue
        items.append(dict(gdata=g, name=sd.name))
        rows.append(dict(name=sd.name, formula=st.composition.reduced_formula, natoms=len(st), code=r["code"],
                         spin=r["spin"], nk=r["nk"], reference=r["reference"], gap=r["gap_eV"], n_targets=n_in))
        log(f"  [ok] {sd.name}: {st.composition.reduced_formula}, {r['nk']} k, {n_in} eigenvalues in the window")
    return items, rows


def finetune_on_dft(train_dir, client=None, val_dir=None, out_dir="finetune_dft", e_lo: float = -3.0,
                    e_hi: float = 3.0, start_lr: float = 1e-4, end_lr: float = 1e-6, num_epochs: int = 40,
                    decay_sigma: float = 1.0, device: str = "cpu", val_every: int = 5, kgrid_n: int = 4,
                    heads_checkpoint: Optional[str] = None, log=None) -> str:
    """Fine-tune the output heads on DFT eigenvalues (eigenvalue loss only). Returns the best checkpoint path; use
    it with ``Client(head=path)`` / ``client.compute(structure, head=path)``."""
    from .multi_finetune import finetune_heads_multi
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, rows = eigenvalue_targets(train_dir, client, e_lo, e_hi, log=log)
    if not train:
        raise ValueError("No usable training material.")
    val = eigenvalue_targets(val_dir, client, e_lo, e_hi, log=log)[0] if val_dir else []
    (out / "targets.json").write_text(json.dumps(rows, indent=1, default=float))
    ckpt = finetune_heads_multi(train, val_targets=val or None, start_lr=float(start_lr), end_lr=float(end_lr),
                                num_epochs=int(num_epochs), energy_range=(float(e_lo), float(e_hi)),
                                decay_sigma=float(decay_sigma), device=device, save_path=str(out),
                                val_every=int(val_every), loss_mode="eig_only", heads_checkpoint=heads_checkpoint,
                                kgrid_n=int(kgrid_n))
    best = out / "HeadsFT_multi_best.pth"
    return str(best if best.exists() else ckpt)
