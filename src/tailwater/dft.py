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
           "align", "kgrid_for", "eigenvalue_targets", "anchor_indices", "finetune_on_dft", "structure_files",
           "test_head", "HeldOutResult"]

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



# ---------------------------------------------------------------------------------------------------------------------
# Held-out test of a fine-tuned head (the desktop app's "Test on held-out set")
# ---------------------------------------------------------------------------------------------------------------------
from dataclasses import dataclass, field


@dataclass
class HeldOutResult:
    """Result of :func:`test_head`: one entry per held-out material in ``materials`` (``name``, ``mae`` in eV and,
    when available, ``mae_raw`` without the head) and the set means ``mean_mae`` / ``mean_mae_raw``.

    For ``target="wannier"`` each material also has the band path (``k_dist``, ``k_node``, ``labels``) and the bands
    ``ref`` (reference H(R), on E - E_F) and ``tw`` (Tailwater with the head) as (nk, nbands) arrays. For
    ``target="eigenvalues"`` it has the matched pairs ``dft`` and ``tw`` (and ``raw``) as flat arrays."""
    target: str
    head: str
    window: tuple
    materials: List[dict] = field(default_factory=list)
    mean_mae: float = float("nan")
    mean_mae_raw: Optional[float] = None
    out_dir: Optional[str] = None

    def summary(self) -> str:
        lines = [f"Held-out set ({self.target}): {len(self.materials)} materials, window "
                 f"[{self.window[0]:+.1f}, {self.window[1]:+.1f}] eV, mean MAE {self.mean_mae * 1000:.1f} meV"
                 + (f" (without the head {self.mean_mae_raw * 1000:.1f} meV)" if self.mean_mae_raw is not None else "")]
        for m in self.materials:
            lines.append(f"  {m['name']:24s} {m['mae'] * 1000:7.1f} meV"
                         + (f"   without head {m['mae_raw'] * 1000:7.1f} meV" if m.get("mae_raw") is not None else ""))
        return "\n".join(lines)

    def plot(self, name=None, ax=None):
        """Bands overlay (``target="wannier"``) or Tailwater-vs-DFT parity (``target="eigenvalues"``) for one
        material (default: the first)."""
        import matplotlib.pyplot as plt
        m = self.materials[0] if name is None else next(x for x in self.materials if x["name"] == name)
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4.5))
        lo, hi = self.window
        if self.target == "wannier":
            for b in range(m["ref"].shape[1]):
                ax.plot(m["k_dist"], m["ref"][:, b], color="0.2", lw=1.4, label="reference" if b == 0 else None)
            for b in range(m["tw"].shape[1]):
                ax.plot(m["k_dist"], m["tw"][:, b], color="tab:red", lw=1.0, ls="--",
                        label="Tailwater + head" if b == 0 else None)
            for x in m["k_node"]:
                ax.axvline(x, color="0.8", lw=0.6)
            ax.set_xticks(m["k_node"])
            ax.set_xticklabels(m["labels"])
            ax.set_xlim(m["k_dist"][0], m["k_dist"][-1])
            ax.set_ylim(lo - 0.5, hi + 0.5)
            ax.set_ylabel("E − E_F (eV)")
        else:
            if m.get("raw") is not None:
                ax.plot(m["dft"], m["raw"], ".", ms=2, color="0.6", label=f"without head ({m['mae_raw'] * 1000:.0f} meV)")
            ax.plot(m["dft"], m["tw"], ".", ms=2, color="tab:red", label=f"with head ({m['mae'] * 1000:.0f} meV)")
            ax.plot([lo, hi], [lo, hi], color="0.3", lw=0.8)
            ax.set_xlabel("DFT (eV)")
            ax.set_ylabel("Tailwater (eV)")
        ax.axhspan(lo, hi, color="0.95", zorder=-1) if self.target == "wannier" else None
        ax.set_title(f"{m['name']}: MAE {m['mae'] * 1000:.1f} meV")
        ax.legend(fontsize=8, loc="upper right")
        return ax

    def as_dict(self) -> dict:
        def j(v):
            return np.round(v, 5).tolist() if isinstance(v, np.ndarray) else v
        return dict(target=self.target, head=self.head, window=list(self.window), mean_mae=self.mean_mae,
                    mean_mae_raw=self.mean_mae_raw, out_dir=self.out_dir,
                    materials=[{k: j(v) for k, v in m.items()} for m in self.materials])


def _bands_on_path(hr, k_vec, elo, ehi, ref=0.0):
    """Eigenvalues (nk, nbands) along the path on E - ref, keeping the bands that come near [elo, ehi]."""
    from .bands import DENSE_BANDS_MAX, NEAR_FERMI_BANDS
    nw = int(hr.num_wann)
    if nw > DENSE_BANDS_MAX:
        E = np.array([np.sort(hr.eigsh_near_fermi(np.asarray(k, float), e_fermi=ref, num=min(nw, NEAR_FERMI_BANDS)))
                      for k in k_vec]) - ref
    else:
        E = np.array([np.linalg.eigvalsh(hr.Hk(np.asarray(k, float)).toarray()) for k in k_vec]) - ref
    inwin = (E.min(0) <= ehi + 1.0) & (E.max(0) >= elo - 1.0)
    return E[:, inwin] if inwin.any() else E


def _band_overlap_mae(e_ref, e_tw, elo, ehi):
    """Mean |ΔE| between reference and model bands inside [elo, ehi], matched by energy order per k-point."""
    diffs = []
    for kr, kt in zip(e_ref, e_tw):
        r = np.sort(kr[(kr >= elo) & (kr <= ehi)])
        t = np.sort(kt[(kt >= elo) & (kt <= ehi)])
        n = min(len(r), len(t))
        if n:
            diffs.append(float(np.abs(r[:n] - t[:n]).mean()))
    return float(np.mean(diffs)) if diffs else float("nan")


def _reference_hr(d: Path):
    """Reference H(R) and .win of a held-out material folder: *_hr.dat (+ .win), *.npz or *.hdf5."""
    import glob
    from .hr import as_hr
    win = next((q for q in [str(d / "wannier90.win")] + sorted(glob.glob(str(d / "*.win"))) if Path(q).exists()), None)
    dat = sorted(glob.glob(str(d / "*_hr.dat"))) or sorted(glob.glob(str(d / "*hr.dat")))
    npz = sorted(glob.glob(str(d / "*_hr.npz"))) or sorted(glob.glob(str(d / "*.npz")))
    hdf = sorted(glob.glob(str(d / "*_hr.hdf5"))) or sorted(glob.glob(str(d / "*_hr.h5")))
    if dat:
        import tbmodels
        return as_hr(tbmodels.Model.from_wannier_files(hr_file=dat[0], win_file=win)), win
    if npz:
        return as_hr(npz[0]), win
    if hdf:
        return as_hr(hdf[0]), win
    return None, win


def test_head(test_dir, head, client=None, e_lo: float = -3.0, e_hi: float = 3.0, target: str = "wannier",
              out_dir=None, compare_raw: Optional[bool] = None, log=print) -> HeldOutResult:
    """Test a fine-tuned head on held-out materials, as the desktop app's "Test on held-out set".

    target="wannier" : ``test_dir`` holds one folder per material with a ``.win`` and a reference H(R)
        (``*_hr.dat``, ``*.npz`` or ``*.hdf5``). Each structure (from the .win) goes through the service with the
        head; bands along the seekpath path are compared with the reference (shifted to E - E_F, E_F from the .win)
        inside [e_lo, e_hi]. ``compare_raw`` (default False) also scores the model without the head.
    target="eigenvalues" : ``test_dir`` holds one DFT run per folder (vasprun.xml, pw.x XML or EIGENVAL, with
        spin-orbit coupling). Model eigenvalues at the DFT k-points are matched to DFT as in training (anchored at
        the gap) and compared inside [e_lo, e_hi]. ``compare_raw`` (default True) also scores the model without
        the head, which the matching needs anyway.

    ``head`` is the fine-tuned heads checkpoint (``.pth``); each structure costs one credit per Hamiltonian (cached
    ones are free). Per-material band CSVs go to ``out_dir`` when given. Returns a :class:`HeldOutResult`
    (``.summary()``, ``.plot(name)``, ``.materials``)."""
    from .api import Client
    from .multi_finetune import parse_win_fermi_energy, structure_from_win
    log = log or (lambda *_: None)
    client = client or Client()
    head = str(Path(head).expanduser())
    if not Path(head).is_file():
        raise FileNotFoundError(f"No heads checkpoint at {head}")
    root = Path(test_dir).expanduser()
    elo, ehi = float(e_lo), float(e_hi)
    out = Path(out_dir).expanduser() if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    if target not in ("wannier", "eigenvalues"):
        raise ValueError("target must be 'wannier' or 'eigenvalues'")
    res = HeldOutResult(target=target, head=head, window=(elo, ehi), out_dir=str(out) if out else None)
    maes, base = [], []

    if target == "eigenvalues":
        subs = _material_folders(root) if root.is_dir() else []
        if not subs:
            raise ValueError("No DFT outputs in the held-out folder (vasprun.xml / pw.x XML / EIGENVAL per material).")
        raw_too = True if compare_raw is None else bool(compare_raw)
        for sd in subs:
            try:
                r = DE.read_folder(sd)
            except Exception as e:
                log(f"  [skip] {sd.name}: {e}")
                continue
            if r["spin"] != "noncollinear":
                log(f"  [skip] {sd.name}: no spin-orbit coupling in this {r['code']} run; Tailwater models include it")
                continue
            st = r["structure"]
            hrs = {"head": client.compute(st, head=head)}
            if raw_too:
                hrs["raw"] = client.compute(st)
            Es = {t: np.array([np.linalg.eigvalsh(h.Hk(k).toarray()) for k in r["kfrac"]]) for t, h in hrs.items()}
            Eref = Es.get("raw", Es["head"])
            idx = anchor_indices(r, Eref, elo, ehi, None)

            def match(Em):
                dft, mod = [], []
                for k in range(len(Em)):
                    t = np.sort(r["eigs"][k][(r["eigs"][k] >= elo) & (r["eigs"][k] <= ehi)])
                    mi = np.asarray(idx[k][:len(t)])
                    ok = (mi >= 0) & (mi < Em.shape[1])
                    dft.append(t[ok]); mod.append(Em[k][mi[ok]])
                dft, mod = np.concatenate(dft), np.concatenate(mod)
                return dft, mod, float(np.abs(dft - mod).mean()) if len(dft) else float("nan")

            dft, tw, mae = match(Es["head"])
            m = dict(name=sd.name, formula=st.composition.reduced_formula, mae=mae, dft=dft, tw=tw,
                     reference=r["reference"], nk=r["nk"], mae_raw=None, raw=None)
            if "raw" in Es:
                _, rw, mae_r = match(Es["raw"])
                m.update(mae_raw=mae_r, raw=rw)
                base.append(mae_r)
            maes.append(mae)
            res.materials.append(m)
            log(f"  {sd.name}: eigenvalue MAE in [{elo:+.1f},{ehi:+.1f}] eV {mae * 1000:.1f} meV"
                + (f" (without the head {m['mae_raw'] * 1000:.1f} meV)" if m["mae_raw"] is not None else ""))
    else:
        from .wannier_wizard import _reciprocal_lattice, _seekpath_auto_path, generate_k_path
        subs = [x for x in sorted(root.iterdir()) if x.is_dir()] if root.is_dir() else []
        folders = [x for x in subs if any(x.glob("*.win"))] or ([root] if any(root.glob("*.win")) else [])
        if not folders:
            raise ValueError("No held-out material folders (each needs a .win and a wannier90 H(R): "
                             "_hr.dat / .npz / .hdf5).")
        for i, d in enumerate(folders):
            ref_hr, win = _reference_hr(d)
            if ref_hr is None or win is None:
                log(f"  {d.name}: no .win + H(R), skipped")
                continue
            st = structure_from_win(win)
            ef = parse_win_fermi_energy(win) or 0.0
            log(f"[{i + 1}/{len(folders)}] {d.name}: {len(st)} atoms, reference E_F {ef:.3f} eV")
            kp, labels, breaks = _seekpath_auto_path(st, symprec=1e-3)
            rec = _reciprocal_lattice(np.asarray(st.lattice.matrix))
            lengths = [0.0 if (j + 1) in breaks else float(np.linalg.norm((kp[j + 1] - kp[j]) @ rec))
                       for j in range(len(kp) - 1)]
            n_path = int(np.clip(sum(lengths) * 25.0, 60, 400))
            k_vec, k_dist, k_node, _sb = generate_k_path(kp, n_path, rec_vecs=rec, breaks=breaks)
            e_ref = _bands_on_path(ref_hr, k_vec, elo - 1.0, ehi + 1.0, ref=ef)       # reference -> E - E_F
            e_tw = _bands_on_path(client.compute(st, head=head), k_vec, elo - 1.0, ehi + 1.0)   # already E - E_F
            mae = _band_overlap_mae(e_ref, e_tw, elo, ehi)
            m = dict(name=d.name, mae=mae, mae_raw=None, ef_ref=ef, k_dist=np.asarray(k_dist),
                     k_node=np.asarray(k_node), labels=list(labels), ref=e_ref, tw=e_tw)
            if compare_raw:
                m["mae_raw"] = _band_overlap_mae(e_ref, _bands_on_path(client.compute(st), k_vec, elo - 1.0,
                                                                       ehi + 1.0), elo, ehi)
                base.append(m["mae_raw"])
            maes.append(mae)
            res.materials.append(m)
            if out:
                with open(out / f"{d.name}_bands.csv", "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["k_dist"] + [f"ref_{b}" for b in range(e_ref.shape[1])]
                               + [f"tw_{b}" for b in range(e_tw.shape[1])])
                    for row in np.column_stack([k_dist, e_ref, e_tw]):
                        w.writerow([f"{x:.6f}" for x in row])
            log(f"  near-E_F band MAE [{elo:+.1f},{ehi:+.1f}] eV: {mae * 1000:.1f} meV"
                + (f" (without the head {m['mae_raw'] * 1000:.1f} meV)" if m["mae_raw"] is not None else ""))
    if not res.materials:
        raise ValueError("No held-out material could be tested.")
    res.mean_mae = float(np.mean(maes))
    res.mean_mae_raw = float(np.mean(base)) if base else None
    log(res.summary().splitlines()[0])
    if out:
        (out / "heldout.json").write_text(json.dumps(res.as_dict(), indent=1, default=float))
    return res
