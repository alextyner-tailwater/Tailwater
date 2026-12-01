"""API client v2: credentials, a content-addressed cache, batched submission and cost estimates.

    client = tailwater.Client()                     # TAILWATER_USER / TAILWATER_PASSWORD, or ~/.config/tailwater
    hr = client.compute(structure)                  # SparseHR (cached: re-running a script spends no credit)
    hrs = client.compute_many(displaced, max_workers=4)
    client.cost(displaced)                          # {"total": 27, "cached": 0, "new": 27}

Many-geometry workflows (Born charges, finite-difference e-ph, defect series) take ``hamiltonian=client`` (or any
callable ``structure -> SparseHR``), so they can run against the hosted API, a cache, or your own backend.

Server options that are not deployed yet are forwarded as query parameters and ignored by older servers:
``hop_threshold`` (-1 = uncut H, every element kept; needed by e-ph / dielectric) and ``return_long_range`` (per-atom outputs
of the long-range heads, read by ``tailwater.long_range_auto.auto`` from ``hr.meta["long_range_latents"]``). :attr:`Client.server_options` lists what this client will send.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
import warnings
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

import numpy as np

__all__ = ["Client", "HamiltonianSource", "resolve_hamiltonian_source", "structure_key"]

_CONFIG_PATHS = (Path("~/.config/tailwater/credentials.json"), Path("~/.tailwater/credentials.json"))


def _default_cache_dir() -> Path:
    if os.environ.get("TAILWATER_CACHE"):
        return Path(os.environ["TAILWATER_CACHE"]).expanduser()
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]).expanduser() / "tailwater" / "hr"
    return Path("~/.cache/tailwater/hr").expanduser()


def structure_key(structure, **options) -> str:
    """Content hash of a structure (lattice, species, wrapped fractional coordinates, atom order) plus request
    options. Round-off below 1e-6 Angstrom / 1e-8 fractional does not change the key."""
    from .structure import canonical
    s = canonical(structure)
    payload = dict(
        lattice=np.round(np.asarray(s.lattice.matrix, float), 6).tolist(),
        species=[str(sp) for sp in s.species],
        frac=np.round(np.asarray(s.frac_coords, float), 8).tolist(),
        options={k: options[k] for k in sorted(options) if options[k] is not None},
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:32]


def _file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class Client:
    """Tailwater API client.

    Parameters
    ----------
    user, password : str, optional
        HTTP Basic credentials. Default: ``TAILWATER_USER`` / ``TAILWATER_PASSWORD`` environment variables, else
        ``~/.config/tailwater/credentials.json`` (``{"user": ..., "password": ..., "api_url": ...}``, mode 600).
    api_url : str, optional
        Default ``TAILWATER_API_URL`` / ``TW_API_URL`` or https://api.tailwater.io.
    model : str, optional
        Hamiltonian model (see ``tailwater.list_models()``); default ``tailwater.DEFAULT_MODEL`` (the current
        model, displayed "Tailwater"). Display names and aliases are accepted; unknown names are sent as given (a newer
        server may offer models this package does not list yet).
    hop_threshold : float, optional
        ``|t|`` cutoff applied by the server (eV). ``-1.0`` asks for the uncut Hamiltonian (every element kept, as the
        desktop app requests it). None = server default (0.01 eV today).
    head : str, optional
        Path to a fine-tuned head checkpoint applied server-side (sparse endpoint).
    cache_dir : str, optional
        Where computed Hamiltonians are cached by content hash (default ``~/.cache/tailwater/hr``,
        ``TAILWATER_CACHE`` overrides). ``use_cache=False`` disables it.
    timeout, retries : request timeout (s, scaled up for large cells) and retry count for 5xx / network errors.
    """

    def __init__(self, user: Optional[str] = None, password: Optional[str] = None, api_url: Optional[str] = None,
                 model: Optional[str] = None, hop_threshold: Optional[float] = None, head: Optional[str] = None,
                 cache_dir: Optional[str] = None, use_cache: bool = True, timeout: float = 600.0,
                 retries: int = 3, verbose: bool = True, return_long_range: bool = False):
        cfg = self._read_config()
        self.user = user or os.environ.get("TAILWATER_USER") or cfg.get("user")
        self.password = password or os.environ.get("TAILWATER_PASSWORD") or cfg.get("password")
        from .client import DEFAULT_API_URL
        self.api_url = (api_url or os.environ.get("TAILWATER_API_URL") or cfg.get("api_url") or DEFAULT_API_URL)
        from .models import MODELS, model_name
        self.model = model_name(model)
        if self.model not in MODELS:
            warnings.warn(f"Model {self.model!r} is not in this package's registry; it is sent to the server as is.")
        self.hop_threshold = hop_threshold
        self.head = head
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else _default_cache_dir()
        self.use_cache = use_cache
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.verbose = verbose
        self.return_long_range = bool(return_long_range)
        self.calls = 0                       # API calls made by this client (credits spent)

    def __repr__(self):
        who = self.user or "<no credentials>"
        from .models import MODELS
        shown = MODELS[self.model].display if self.model in MODELS else self.model
        return (f"Client({who} @ {self.api_url}, model={shown}, "
                f"hop_threshold={self.hop_threshold}, cache={'on' if self.use_cache else 'off'})")

    # ---- configuration ----
    @staticmethod
    def _read_config() -> dict:
        for p in _CONFIG_PATHS:
            p = p.expanduser()
            if p.is_file():
                try:
                    mode = p.stat().st_mode
                    if mode & (stat.S_IRWXG | stat.S_IRWXO):
                        warnings.warn(f"{p} is readable by other users; run `chmod 600 {p}`.")
                    return json.loads(p.read_text())
                except Exception as e:
                    warnings.warn(f"Could not read {p}: {e}")
        return {}

    @staticmethod
    def save_credentials(user: str, password: str, api_url: Optional[str] = None, path: Optional[str] = None):
        """Write ``~/.config/tailwater/credentials.json`` with mode 600."""
        p = Path(path).expanduser() if path else _CONFIG_PATHS[0].expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        data = dict(user=user, password=password)
        if api_url:
            data["api_url"] = api_url
        fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.chmod(p, 0o600)
        return str(p)

    @property
    def server_options(self) -> dict:
        """Query parameters this client sends on every Hamiltonian request (None values are not sent)."""
        return {"hop_threshold": self.hop_threshold,
                "return_long_range": "true" if self.return_long_range else None}

    def _require_credentials(self):
        if not (self.user and self.password):
            raise PermissionError("No Tailwater credentials: pass user/password, set TAILWATER_USER and "
                                  "TAILWATER_PASSWORD, or call Client.save_credentials(...).")

    def credits(self) -> int:
        """Remaining credit balance (free call)."""
        from .client import remaining_credits
        self._require_credentials()
        return remaining_credits(self.user, self.password, api_url=self.api_url)

    # ---- cache ----
    def _options(self, model, hop_threshold, head, extra):
        if self.return_long_range:
            extra = dict(extra or {}, return_long_range="true")
        return dict(api_url=self.api_url.rstrip("/"), model=model, hop_threshold=hop_threshold,
                    head=_file_sha(head) if head else None,
                    extra=json.dumps(extra, sort_keys=True) if extra else None)

    def key(self, structure, model=None, hop_threshold=None, head=None, extra_params=None) -> str:
        m, h, hd = self._resolve(model, hop_threshold, head)
        return structure_key(structure, **self._options(m, h, hd, extra_params))

    def _resolve(self, model, hop_threshold, head):
        from .models import model_name
        return (model_name(model) if model is not None else self.model,
                hop_threshold if hop_threshold is not None else self.hop_threshold,
                head if head is not None else self.head)

    def cached(self, structure, **kw) -> bool:
        return self.use_cache and (self.cache_dir / self.key(structure, **kw) / "wannier90_hr.npz").is_file()

    def cost(self, structures: Iterable, **kw) -> dict:
        """How many API calls (credits) computing ``structures`` would take, given the cache."""
        keys = [self.key(s, **kw) for s in structures]
        uniq = list(dict.fromkeys(keys))
        cached = sum(1 for k in uniq if self.use_cache and (self.cache_dir / k / "wannier90_hr.npz").is_file())
        return dict(total=len(keys), unique=len(uniq), cached=cached, new=len(uniq) - cached)

    def clear_cache(self):
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)

    # ---- compute ----
    def compute(self, structure, *, model: Optional[str] = None, hop_threshold: Optional[float] = None,
                head: Optional[str] = None, workdir: Optional[str] = None, extra_params: Optional[dict] = None,
                use_cache: Optional[bool] = None, return_paths: bool = False):
        """One structure -> :class:`~tailwater.SparseHR` (sparse endpoint; one credit unless cached).

        The structure is canonicalised first (coordinates wrapped into [0, 1) with round-off snapped to the
        face), so equivalent inputs share a cache entry and atoms never land on the far side of the cell. The
        returned Hamiltonian carries ``basis`` (from the server's meta.json / input.win) and ``meta``
        (model, head, hop_threshold, key). ``workdir`` additionally keeps a copy of the server output there."""
        from .sparse import SparseHR
        from .structure import canonical
        model, hop_threshold, head = self._resolve(model, hop_threshold, head)
        use_cache = self.use_cache if use_cache is None else use_cache
        st = canonical(structure)
        key = structure_key(st, **self._options(model, hop_threshold, head, extra_params))
        cdir = self.cache_dir / key
        npz = cdir / "wannier90_hr.npz"
        if not (use_cache and npz.is_file()):
            self._require_credentials()
            tmp = Path(tempfile.mkdtemp(prefix="tw_"))
            try:
                paths = self._call(st, tmp, model, hop_threshold, head, extra_params)
                if "npz" not in paths:
                    raise RuntimeError(f"The API returned no sparse Hamiltonian: {sorted(paths)}")
                cdir.mkdir(parents=True, exist_ok=True)
                for f in tmp.iterdir():
                    if f.is_file() and f.suffix in (".npz", ".json", ".win", ".cif", ".note"):
                        shutil.copy2(f, cdir / f.name)
                (cdir / "request.json").write_text(json.dumps(dict(
                    model=model, hop_threshold=hop_threshold, head=head, extra_params=extra_params,
                    api_url=self.api_url, when=time.strftime("%Y-%m-%d %H:%M:%S"), n_atoms=len(st)), indent=1))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        elif self.verbose:
            print(f"[tailwater] cache hit {key[:10]} ({st.composition.reduced_formula}, {len(st)} atoms)")
        hr = SparseHR.load(str(npz))
        from .hr import basis_of
        try:
            hr.basis = basis_of(hr, structure=st, folder=cdir)
        except ValueError:
            pass
        hr.meta.update(model=model, hop_threshold=hop_threshold, head=head, key=key, source="api",
                       api_url=self.api_url)
        if (cdir / "lr_heads.npz").is_file():           # per-atom long-range head outputs (return_long_range)
            hr.meta["long_range_latents"] = str(cdir / "lr_heads.npz")
        if workdir:
            w = Path(workdir)
            w.mkdir(parents=True, exist_ok=True)
            for f in cdir.iterdir():
                shutil.copy2(f, w / f.name)
            st.to(filename=str(w / "Structure.cif"))
        return (hr, cdir) if return_paths else hr

    def _call(self, st, outdir, model, hop_threshold, head, extra_params):
        from .client import tw_api_call
        params = dict(extra_params or {})
        if self.return_long_range:
            params["return_long_range"] = "true"
        if hop_threshold is not None:
            params["hop_threshold"] = hop_threshold
        timeout = self.timeout * (3 if len(st) > 150 else 1)
        last = None
        for attempt in range(self.retries + 1):
            try:
                paths = tw_api_call(st, self.user, self.password, str(outdir), "tw", api_url=self.api_url,
                                    timeout=timeout, model=model, output_format="sparse", head_checkpoint=head,
                                    extra_params=params or None, save_cif=False)
                self.calls += 1
                if self.verbose:
                    print(f"[tailwater] API {st.composition.reduced_formula} ({len(st)} atoms) done")
                return paths
            except (PermissionError, FileNotFoundError, ValueError):
                raise
            except Exception as e:                       # network / 5xx: retry with backoff
                msg = str(e)
                if "API returned 400" in msg and "model" in msg.lower():
                    from .models import get_model
                    try:
                        shown = get_model(model).display
                    except KeyError:
                        shown = model
                    raise ValueError(f"The API at {self.api_url} does not serve the model {shown!r} "
                                     f"({msg[:300]}). Choose another with Client(model=...).") from e
                if "402" in msg or "401" in msg or "API returned 4" in msg:
                    raise
                last = e
                if attempt < self.retries:
                    wait = 2.0 * 2 ** attempt
                    if self.verbose:
                        print(f"[tailwater] {type(e).__name__}: {msg[:120]} — retry in {wait:.0f} s")
                    time.sleep(wait)
        raise RuntimeError(f"API call failed after {self.retries + 1} attempts: {last}") from last

    def compute_many(self, structures: Sequence, max_workers: int = 4, raise_on_error: bool = True,
                     progress: Optional[Callable[[int, int], None]] = None, **kw) -> List:
        """Many structures, concurrently (cached ones cost nothing). Returns SparseHRs in input order; with
        ``raise_on_error=False`` failed entries are the exception objects instead."""
        structures = list(structures)
        out = [None] * len(structures)
        # identical structures are computed once (otherwise two threads could both miss the cache and pay twice)
        keys = [self.key(s, **{k: kw[k] for k in ("model", "hop_threshold", "head", "extra_params") if k in kw})
                for s in structures]
        first = {}
        for i, k in enumerate(keys):
            first.setdefault(k, i)
        uniq = sorted(first.values())
        done = 0
        res = {}
        with cf.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
            futs = {ex.submit(self.compute, structures[i], **kw): i for i in uniq}
            for f in cf.as_completed(futs):
                i = futs[f]
                try:
                    res[keys[i]] = f.result()
                except Exception as e:
                    if raise_on_error:
                        for g in futs:
                            g.cancel()
                        raise
                    res[keys[i]] = e
                done += 1
                if progress:
                    progress(done, len(uniq))
        for i, k in enumerate(keys):
            out[i] = res[k]
        return out

    def __call__(self, structure):
        """A Client is itself a ``structure -> SparseHR`` Hamiltonian source."""
        return self.compute(structure)


class HamiltonianSource:
    """Adapter giving workflows one interface over a Client, a plain callable, or a precomputed mapping.

    ``source(structure)`` -> SparseHR; ``source.many(structures)`` batches when the backend supports it;
    ``source.cost(structures)`` estimates API calls (0 for non-API sources)."""

    def __init__(self, backend):
        self.backend = backend

    def __call__(self, structure):
        return self.backend(structure)

    def many(self, structures, **kw):
        if isinstance(self.backend, Client):
            return self.backend.compute_many(structures, **kw)
        return [self.backend(s) for s in structures]

    def cost(self, structures) -> dict:
        if isinstance(self.backend, Client):
            return self.backend.cost(structures)
        n = len(list(structures))
        return dict(total=n, unique=n, cached=0, new=0)


def resolve_hamiltonian_source(hamiltonian) -> HamiltonianSource:
    """Client | callable(structure) -> SparseHR | HamiltonianSource  ->  HamiltonianSource."""
    if isinstance(hamiltonian, HamiltonianSource):
        return hamiltonian
    if hamiltonian is None:
        return HamiltonianSource(Client())
    if callable(hamiltonian):
        return HamiltonianSource(hamiltonian)
    raise TypeError("hamiltonian must be a tailwater.Client or a callable structure -> SparseHR")
