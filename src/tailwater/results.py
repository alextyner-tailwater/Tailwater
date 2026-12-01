"""Saved results: keep every finished calculation's payload on disk so it can be shown again after a restart,
and load results from files (this app's own outputs, or curves computed elsewhere).

Layout, per material folder:
    results/<key>.json     {"tailwater_result": 1, "kind", "key", "label", "saved", "material", "params", "result"}

`result` is exactly the payload the page received when the job finished, so restoring it re-uses the same
plotting code. Runs made before this store existed are still found from their native files
(dos_<model>.csv, wannierberri/wb_<calc>.npz, wannierberri/kpm_<calc>.npz) and listed as "native".

Imported curves that are not this app's own format become *reference* curves (kind "ref_dos" or "ref_curve"),
drawn dashed on top of the DOS or Transport plot.
"""
from __future__ import annotations

import csv
import io
import json
import re
import time
from pathlib import Path

import numpy as np

FORMAT = 1
# job kinds whose results are kept (masses / current-density images / fits are cheap or file-based already)
RESULT_KINDS = {"bands", "dos", "ldos", "surface", "negf", "phonons", "eph_fd", "wannierberri", "bonding", "fermi",
                "dielectric"}
KIND_LABEL = {"bands": "Band structure", "dos": "Density of states", "ldos": "Real-space DOS", "surface": "Surface spectrum",
              "negf": "NEGF transmission", "phonons": "Phonons", "eph_fd": "Electron-phonon", "dielectric": "Dielectric constant", "wannierberri": "Transport / optics",
              "bonding": "Bonding (COHP)", "fermi": "Fermi surface", "ref_dos": "Reference DOS (imported)",
              "ref_curve": "Reference curve (imported)"}
CALC_LABEL = {"ohmic": "Ohmic conductivity", "ahc": "Anomalous Hall", "shc": "Spin Hall", "hall": "Ordinary Hall",
              "bcd": "Berry curvature dipole", "nldrude": "Nonlinear Drude", "dos": "DOS (WannierBerri)",
              "cumdos": "Cumulative DOS", "optcond": "Optical conductivity", "eps": "Dielectric function",
              "shc_dyn": "Dynamic spin Hall", "shift": "Shift current", "injection": "Injection current",
              "kpm_cond": "KPM conductivity σ(E)", "kpm_optcond": "KPM optical conductivity σ(ω)"}
FREQ_CALCS = {"optcond", "eps", "shc_dyn", "shift", "injection", "kpm_optcond"}
RESULT_EXTS = {".json", ".npz", ".csv", ".dat", ".txt", ".tsv"}
MAX_IMPORT_BYTES = 300 * 1024 * 1024
_SAFE = re.compile(r"[^A-Za-z0-9_.+-]+")


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def _rdir(project_dir: Path) -> Path:
    return Path(project_dir) / "results"


PER_MODEL = {"ldos", "fermi", "wannierberri", "bonding", "negf", "surface"}


def _model_of(result) -> str:
    """The model tag a result was computed from (model_tag stamped by the server; older results carry `tag`)."""
    if not isinstance(result, dict):
        return ""
    t = result.get("model_tag") or result.get("tag")
    return t if isinstance(t, str) and t.replace("_", "").isalnum() else ""


def key_for(kind: str, result: dict) -> str:
    """One saved file per (kind, model): computing a long-range result no longer overwrites the raw one."""
    if kind in ("dos", "bands") and isinstance(result, dict):
        tags = sorted({s.get("tag") for s in result.get("series") or [] if isinstance(s, dict) and s.get("tag")})
        return f"{kind}.{'+'.join(tags)}" if tags else kind
    base = kind
    if kind == "wannierberri" and isinstance(result, dict) and result.get("calc"):
        base = f"wannierberri.{result['calc']}"
    tag = _model_of(result) if kind in PER_MODEL else ""
    return f"{base}.{tag}" if tag else base


MODEL_NAMES = {"raw": "raw", "long_range": "long-range", "projected": "projected", "hubbard": "Hubbard U",
               "finetuned": "fine-tuned head"}


def label_for(kind: str, result: dict) -> str:
    if kind == "wannierberri" and isinstance(result, dict):
        lab = CALC_LABEL.get(result.get("calc"), str(result.get("calc")))
        t = _model_of(result)
        return f"{lab} · {MODEL_NAMES.get(t, t)}" if t else lab
    if kind in ("ref_dos", "ref_curve") and isinstance(result, dict):
        return f"{result.get('name', 'imported')} ({'DOS' if kind == 'ref_dos' else 'curve'})"
    models = []
    if isinstance(result, dict):
        for s in result.get("series", []) or []:
            if isinstance(s, dict) and s.get("tag"):
                models.append(str(s["tag"]))
        if result.get("model"):
            models.append(str(result["model"]))
        if kind in PER_MODEL and _model_of(result):
            models.append(MODEL_NAMES.get(_model_of(result), _model_of(result)))
    base = KIND_LABEL.get(kind, kind)
    return f"{base} · {', '.join(dict.fromkeys(models))}" if models else base


def save(project_dir, kind, result, material=None, params=None, key=None, source="computed", label=None):
    """Write one result; never raises (a failed save must not fail the calculation)."""
    try:
        d = _rdir(project_dir)
        d.mkdir(parents=True, exist_ok=True)
        key = key or key_for(kind, result)
        env = dict(tailwater_result=FORMAT, kind=kind, key=key, label=label or label_for(kind, result),
                   saved=time.strftime("%Y-%m-%d %H:%M:%S"), material=material, source=source,
                   params=params, result=result)
        tmp = d / f".{_SAFE.sub('_', key)}.json.tmp"
        tmp.write_text(json.dumps(env, default=_jsonable, separators=(",", ":")))
        tmp.replace(d / f"{_SAFE.sub('_', key)}.json")
        return key
    except Exception as e:                                            # pragma: no cover - disk full etc.
        print(f"Note: could not save this result for later ({type(e).__name__}: {e}).")
        return None


def _peek(path: Path) -> dict:
    """Read only the envelope header of a saved result (everything before "result")."""
    with open(path, "rb") as f:
        head = f.read(4096).decode("utf-8", "ignore")
    meta = {}
    for k in ("kind", "key", "label", "saved", "material", "source"):
        m = re.search(r'"%s":("(?:[^"\\]|\\.)*"|null)' % k, head)
        if m:
            meta[k] = json.loads(m.group(1))
    return meta


def list_saved(project_dir) -> list:
    """Saved results (newest first), plus runs from before the store existed, found from native files."""
    pd = Path(project_dir)
    out, have = [], {}
    d = _rdir(pd)
    if d.is_dir():
        for f in d.glob("*.json"):
            try:
                m = _peek(f)
            except OSError:
                continue
            if not m.get("kind"):
                continue
            m.update(id=f.stem, size=f.stat().st_size, mtime=f.stat().st_mtime, origin="saved")
            out.append(m)
            have[m.get("key")] = max(have.get(m.get("key"), 0), m["mtime"])
    for f, kind, key in _native_candidates(pd):
        # skip a native file when a saved result supersedes it (same key, or a saved DOS newer than the csv)
        newer = have.get(key, 0) or (have.get("dos", 0) if kind == "dos" else 0)
        if newer and newer >= f.stat().st_mtime - 5:
            continue
        out.append(dict(id="native:" + str(f.relative_to(pd)), kind=kind, key=key,
                        label=label_for(kind, _native_stub(kind, key)) + " (from files)",
                        saved=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.stat().st_mtime)),
                        size=f.stat().st_size, mtime=f.stat().st_mtime, origin="native", source="native"))
    out.sort(key=lambda m: m.get("mtime", 0), reverse=True)
    return out


def _native_stub(kind, key):
    if kind == "wannierberri":
        return dict(calc=key.split(".", 1)[1])
    return dict(series=[dict(tag=key.split(".", 1)[1])]) if "." in key else {}


def _native_candidates(pd: Path):
    for f in sorted(pd.glob("dos_*.csv")):
        yield f, "dos", f"dos.{f.stem[4:]}"
    wb = pd / "wannierberri"
    if wb.is_dir():
        for f in sorted(wb.glob("wb_*.npz")):
            yield f, "wannierberri", f"wannierberri.{f.stem[3:]}"
        for f in sorted(wb.glob("kpm_*.npz")):
            yield f, "wannierberri", f"wannierberri.{f.stem[4:]}"


def load(project_dir, rid: str) -> dict:
    pd = Path(project_dir)
    if rid.startswith("native:"):
        f = (pd / rid[len("native:"):]).resolve()
        if pd.resolve() not in f.parents:
            raise ValueError("That file is outside this material's folder.")
        env = from_native(f)
        if env is None:
            raise ValueError(f"Not a recognised Tailwater result file: {f.name}")
        return env
    f = _rdir(pd) / f"{_SAFE.sub('_', rid)}.json"
    if not f.exists():
        raise FileNotFoundError(f"No saved result '{rid}'.")
    return json.loads(f.read_text())


def delete(project_dir, rid: str):
    if rid.startswith("native:"):
        raise ValueError("Results found from the calculation's own files are not deleted here; remove the file itself.")
    f = _rdir(Path(project_dir)) / f"{_SAFE.sub('_', rid)}.json"
    if f.exists():
        f.unlink()


# ------------------------------------------------------------------------------------------------ native files
def _wb_payload(calc, x, data, file, job=None):
    data = np.asarray(data)
    if data.ndim == 1:
        data = data[:, None]
    flat = data.reshape(data.shape[0], -1)
    job = job or {}
    nk = job.get("nk") or [0, 0, 0]
    if isinstance(nk, int):
        nk = [nk] * 3
    res = dict(calc=calc, x=np.round(np.asarray(x, float), 5).tolist(), shape=list(data.shape),
               model=job.get("model", "raw"), seconds=job.get("seconds", "—"), nk=list(nk), file=str(file),
               complex=bool(np.iscomplexobj(flat)))
    if np.iscomplexobj(flat):
        res["re"] = np.round(flat.real, 6).tolist()
        res["im"] = np.round(flat.imag, 6).tolist()
    else:
        res["re"] = np.round(flat.astype(float), 6).tolist()
    return res


def _envelope(kind, result, source, key=None, material=None):
    return dict(tailwater_result=FORMAT, kind=kind, key=key or key_for(kind, result), label=label_for(kind, result),
                saved=time.strftime("%Y-%m-%d %H:%M:%S"), material=material, source=source, params=None, result=result)


def from_native(f: Path):
    """This app's own output files -> a full result envelope (None if the file is not one of them)."""
    f = Path(f)
    name = f.name
    if f.suffix == ".json":
        try:
            env = json.loads(f.read_text())
        except Exception:
            return None
        return env if isinstance(env, dict) and env.get("tailwater_result") and env.get("kind") else None
    if f.suffix == ".npz":
        try:
            z = np.load(f, allow_pickle=False)
        except Exception:
            return None
        keys = set(z.files)
        m = re.match(r"(?:wb|kpm)_(.+)\.npz$", name)
        if keys >= {"x", "data"}:
            calc = m.group(1) if m else None
            if calc not in CALC_LABEL:
                return None
            job = {}
            jf = f.with_name(f"job_{calc}.json")
            if jf.exists():
                try:
                    job = json.loads(jf.read_text())
                except Exception:
                    job = {}
            return _envelope("wannierberri", _wb_payload(calc, z["x"], z["data"], f, job), "native")
        if keys >= {"x", "sigma"}:
            calc = m.group(1) if m else "kpm_cond"
            if calc not in ("kpm_cond", "kpm_optcond"):
                calc = "kpm_optcond" if float(np.min(z["x"])) >= 0 else "kpm_cond"
            return _envelope("wannierberri", _wb_payload(calc, z["x"], np.asarray(z["sigma"], float), f), "native")
        return None
    if f.suffix == ".csv" and name.startswith("dos_"):
        try:
            hdr, cols = _read_table(f)
        except Exception:
            return None
        if len(cols) >= 2 and hdr and hdr[0].lower().startswith("energy") and "dos" in hdr[1].lower():
            tag = f.stem[4:] or "raw"
            res = dict(series=[dict(tag=tag, energies=np.round(cols[0], 5).tolist(),
                                    dos=np.round(cols[1], 6).tolist(), file=str(f))])
            return _envelope("dos", res, "native", key=f"dos.{tag}")
    return None


# ------------------------------------------------------------------------------------------------ external curves
def _read_table(f: Path):
    """Numeric columns from a CSV / whitespace / tab table. Comment lines (#, %, !, //) are skipped; a first
    non-numeric line (or a last comment line made of words) supplies column names."""
    text = Path(f).read_text(errors="ignore")
    rows, hdr, last_comment = [], None, None
    for raw in io.StringIO(text):
        line = raw.strip()
        if not line:
            continue
        if line[0] in "#%!" or line.startswith("//"):
            last_comment = line.lstrip("#%!/ ").strip()
            continue
        parts = [p for p in re.split(r"[,\s;]+", line) if p]
        try:
            vals = [float(p.replace("D", "E").replace("d", "e")) for p in parts]
        except ValueError:
            if not rows and hdr is None:
                hdr = [p.strip().strip('"') for p in next(csv.reader([line]))] if "," in line else parts
            continue
        rows.append(vals)
    if not rows:
        raise ValueError("No numeric data found in that file.")
    n = min(len(r) for r in rows)
    if n < 2:
        raise ValueError("The file needs at least two numeric columns (x and y).")
    arr = np.array([r[:n] for r in rows], float)
    if hdr is None and last_comment:
        cand = [p for p in re.split(r"[,\s;]+", last_comment) if p]
        if len(cand) >= n:
            hdr = cand[-n:] if len(cand) > n else cand
    if hdr is not None and len(hdr) != n:
        hdr = hdr[:n] if len(hdr) > n else hdr + [f"col{i}" for i in range(len(hdr), n)]
    return hdr, [arr[:, i] for i in range(n)]


X_KEYS = ("x", "energies", "energy", "e", "efermi", "omega", "w", "freq", "frequency", "mu")


def _read_npz_curves(f: Path):
    z = np.load(f, allow_pickle=False)
    keys = list(z.files)
    xk = next((k for k in keys if k.lower() in X_KEYS and np.asarray(z[k]).ndim == 1), None)
    if xk is None:
        raise ValueError(f"No x-axis array found in {f.name} (looked for {', '.join(X_KEYS[:6])}…).")
    x = np.asarray(z[xk], float)
    names, ys = [], []
    for k in keys:
        if k == xk:
            continue
        a = np.asarray(z[k])
        if a.ndim == 0 or a.shape[0] != len(x) or not np.issubdtype(a.dtype, np.number):
            continue
        a = a.reshape(len(x), -1)
        for j in range(a.shape[1]):
            col = a[:, j]
            if np.iscomplexobj(col):
                if np.any(col.imag):
                    names.append(f"Im {k}" + (f"[{j}]" if a.shape[1] > 1 else "")); ys.append(col.imag)
                col = col.real
                names.append(f"Re {k}" + (f"[{j}]" if a.shape[1] > 1 else "")); ys.append(col)
            else:
                names.append(k + (f"[{j}]" if a.shape[1] > 1 else "")); ys.append(col.astype(float))
    if not ys:
        raise ValueError(f"No y-data arrays of length {len(x)} in {f.name}.")
    return xk, x, names, ys


def from_external(f: Path, target: str, label: str = None, xlabel: str = None, ylabel: str = None):
    """A curve file computed elsewhere -> a reference envelope ("ref_dos" or "ref_curve")."""
    f = Path(f)
    if f.suffix.lower() == ".npz":
        xname, x, names, ys = _read_npz_curves(f)
    else:
        hdr, cols = _read_table(f)
        xname = hdr[0] if hdr else "x"
        x, ys = cols[0], cols[1:]
        names = hdr[1:] if hdr else ([f.stem] if len(ys) == 1 else [f"{f.stem} col{i + 1}" for i in range(len(ys))])
    order = np.argsort(x, kind="stable")
    name = label or f.stem
    kind = "ref_dos" if target == "dos" else "ref_curve"
    series = [dict(name=str(n), y=np.round(np.asarray(y, float)[order], 8).tolist()) for n, y in zip(names, ys)]
    res = dict(name=name, file=str(f), x=np.round(np.asarray(x, float)[order], 8).tolist(), xname=str(xname),
               series=series, xlabel=xlabel, ylabel=ylabel)
    return _envelope(kind, res, "imported", key=f"{kind}.{_SAFE.sub('_', name)}")


def import_file(project_dir, path, target="auto", label=None, material=None):
    """Bring a file into this material's saved results. Our own files (saved .json, dos_*.csv, wb_*/kpm_*.npz)
    restore as real results; anything else becomes a reference curve on the `target` plot ("dos" | "transport")."""
    f = Path(path).expanduser()
    if not f.is_file():
        raise FileNotFoundError(f"No such file: {f}")
    if f.suffix.lower() not in RESULT_EXTS:
        raise ValueError(f"Unsupported file type {f.suffix} (use {', '.join(sorted(RESULT_EXTS))}).")
    if f.stat().st_size > MAX_IMPORT_BYTES:
        raise ValueError("That file is too large to import (over 300 MB).")
    env = None if target in ("dos", "transport") and not f.name.startswith(("dos_", "wb_", "kpm_")) and f.suffix != ".json" \
        else from_native(f)
    if env is None:
        if f.suffix.lower() == ".json":
            raise ValueError("That .json is not a saved Tailwater result.")
        env = from_external(f, "dos" if target == "dos" else "transport", label=label)
    else:
        env["source"] = "imported"
        foreign = Path(project_dir).resolve() not in f.resolve().parents or "imported_files" in f.parts
        if foreign:                                     # from elsewhere: never shadow this material's own run
            src = f.parent.parent if f.parent.name in ("wannierberri", "results") else f.parent
            tag = label or (f.stem if "imported_files" in f.parts else src.name) or f.stem
            env["key"] = f"{env['key']}@{_SAFE.sub('_', tag)}"
            env["label"] = f"{env.get('label', '')} — imported ({tag})"
    key = save(project_dir, env["kind"], env["result"], material=material or env.get("material"),
               params=env.get("params"), key=env["key"], source="imported", label=env.get("label"))
    if key is None:
        raise OSError("Could not write the imported result.")
    env["id"] = _SAFE.sub("_", key)
    return env


# =====================================================================================================================
# Python-package entry points (tailwater.<Result>.save / load_result)
# =====================================================================================================================
def save_result(path, kind: str, result: dict, label: str = None, params: dict = None, material: str = None) -> str:
    """Write one result as a JSON envelope (the desktop app's saved-result format, ``source="python"``).

    ``path`` may be a file (``.json`` added if missing) or a material folder, in which case the file goes to
    ``<folder>/results/<kind>_<time>.json`` where the app's Results panel lists it. The payload is the result
    object's ``as_dict()`` (the package's schema, which can differ from the app's own payload for that kind)."""
    p = Path(path)
    if p.is_dir() or (not p.suffix and not p.exists() and str(path).endswith(("/", "\\"))):
        rdir = _rdir(p)
        rdir.mkdir(parents=True, exist_ok=True)
        stem = f"{_SAFE.sub('_', kind)}_{time.strftime('%Y%m%d_%H%M%S')}"
        p, n = rdir / f"{stem}.json", 1
        while p.exists():                                  # several results of one kind within a second
            n += 1
            p = rdir / f"{stem}_{n}.json"
    elif p.suffix != ".json":
        p = p.with_suffix(".json")
    p.parent.mkdir(parents=True, exist_ok=True)
    from . import __version__
    env = {"tailwater_result": FORMAT, "kind": kind, "key": p.stem, "label": label or KIND_LABEL.get(kind, kind),
           "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "material": material, "params": params or {},
           "source": "python", "tailwater_version": __version__, "result": result}
    p.write_text(json.dumps(env, default=_jsonable, separators=(",", ":")))
    return str(p)


def load_result(path):
    """Read a saved envelope back: returns the matching Result object when the kind is known (bands, dos, ...),
    else ``(kind, payload dict)``."""
    env = json.loads(Path(path).read_text())
    if env.get("tailwater_result") is None:
        raise ValueError(f"{path} is not a tailwater result file")
    kind, res = env.get("kind"), env.get("result")
    if env.get("source") == "python":
        if kind == "bands":
            from .bands import BandsResult
            return BandsResult.from_dict(res)
        if kind == "dos":
            from .bands import DOSResult
            return DOSResult.from_dict(res)
    return kind, res
