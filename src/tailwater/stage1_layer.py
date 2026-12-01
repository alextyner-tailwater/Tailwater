"""The built-in long-range shift as a fixed layer after the fine-tunable heads.

Hamiltonians of the current Tailwater model carry a smoothed long-range shift: H = H_heads(embeddings) + diag(U), one constant U per
atom on all of that atom's orbitals. U comes from the frozen backbone (the long-range head reads the backbone's block
outputs) and the positions, never from the heads. The API and the desktop app add it on top of any head, including a
fine-tuned one.

So fine-tuning must see the same thing: the heads are trained with U in the loop, H_heads + U compared against the target
(DFT eigenvalues, a Wannier Hamiltonian, or the served H, which already contains U). The heads then learn only what
the long-range shift does not capture, and the H served later with the fine-tuned head (heads + U, added by the server) is the one
that was fitted.

Mechanics: attach the per-atom shift to the embeddings graph as ``gdata.stage1_U`` (eV, graph atom order);
``HeadsOnlyV4.forward`` adds it to the on-site diagonal right after the s' constants. Every loss, export and local
evaluation goes through that forward, so nothing else needs to know about it. The shift comes from the bundle's
``lr_heads.npz`` (``U_s1``), which the API returns with ``return_long_range=true`` and the desktop app's local service
writes next to every Hamiltonian.

    from tailwater.stage1_layer import attach_stage1
    attach_stage1(gdata, "bundle/lr_heads.npz", LM=LM)        # before training
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

__all__ = ["load_stage1_shift", "attach_stage1", "find_stage1_latents", "target_stage1_info", "resolve_stage1",
           "fetch_embeddings_with_stage1", "store_latents_in_embeddings"]

LATENTS_NAME = "lr_heads.npz"
NEGLIGIBLE_EV = 1e-3            # |U| below this everywhere = single material: the layer is a no-op


def find_stage1_latents(*paths) -> Optional[str]:
    """The ``lr_heads.npz`` sitting next to any of ``paths`` (files or folders), or None."""
    for p in paths:
        if not p:
            continue
        d = p if os.path.isdir(p) else os.path.dirname(os.path.abspath(p))
        f = os.path.join(d, LATENTS_NAME)
        if os.path.isfile(f):
            return f
    return None


def target_stage1_info(*paths) -> Optional[dict]:
    """meta.json["stage1"] next to any of ``paths`` (what the server / local service applied), or None."""
    for p in paths:
        if not p:
            continue
        d = p if os.path.isdir(p) else os.path.dirname(os.path.abspath(p))
        f = os.path.join(d, "meta.json")
        if os.path.isfile(f):
            try:
                s1 = json.load(open(f)).get("stage1")
            except Exception:
                continue
            if isinstance(s1, dict):
                return s1
    return None


def _positions_match(pos_a, pos_b, LM, tol=1e-3) -> bool:
    """Same sites in the same order, positions compared modulo the lattice (the API wraps them)."""
    pos_a, pos_b = np.asarray(pos_a, float), np.asarray(pos_b, float)
    if pos_a.shape != pos_b.shape:
        return False
    if LM is None:
        return bool(np.allclose(pos_a, pos_b, atol=tol))
    L = np.asarray(LM, float)
    df = (pos_a - pos_b) @ np.linalg.inv(L)
    df -= np.round(df)
    return bool(np.abs(df @ L).max() < tol)


def load_stage1_shift(src, n_atoms: Optional[int] = None, positions=None, LM=None) -> np.ndarray:
    """Per-atom long-range shift U (eV) from an ``lr_heads.npz`` path or a latents dict. Checks the atom count and, when
    both are known, the positions (modulo the lattice). A file whose long-range shift was not applied gives zeros."""
    if isinstance(src, dict):
        d = dict(src)
    else:
        z = np.load(src, allow_pickle=False)
        d = {k: z[k] for k in z.files}
    if "U_s1" not in d:
        raise ValueError(f"{src!r} has no U_s1: it was not written with the built-in long-range shift")
    U = np.asarray(d["U_s1"], float).reshape(-1)
    if "stage1_applied" in d and not int(np.asarray(d["stage1_applied"])):
        U = np.zeros_like(U)
    if n_atoms is not None and len(U) != int(n_atoms):
        raise ValueError(f"long-range latents have {len(U)} atoms, the embeddings {n_atoms}: not the same structure")
    if positions is not None and "positions" in d and not _positions_match(d["positions"], positions, LM):
        raise ValueError("long-range latents and embeddings have different atom positions: not the same structure")
    return U


def _graph_positions(gdata, atoms=None):
    if atoms:
        try:
            return np.array([p for _, p in atoms], float)
        except Exception:
            pass
    pos = getattr(gdata, "pos", None)
    return None if pos is None else np.asarray(pos.detach().cpu() if hasattr(pos, "detach") else pos, float)


def attach_stage1(gdata, src, atoms=None, LM=None) -> np.ndarray:
    """Attach the long-range shift from ``src`` to ``gdata`` as ``gdata.stage1_U`` (float32 tensor, one entry per node).
    Returns U. ``atoms`` / ``LM`` (the embedding payload's) enable the position check."""
    import torch
    n = int(gdata.node_features.shape[0])
    U = load_stage1_shift(src, n_atoms=n, positions=_graph_positions(gdata, atoms), LM=LM)
    gdata.stage1_U = torch.as_tensor(U, dtype=torch.float32)
    return U


def resolve_stage1(gdata, stage1="auto", *near, atoms=None, LM=None, payload=None,
                   verbose=True) -> Optional[np.ndarray]:
    """Attach the long-range shift for a fine-tune, following ``stage1``:

    "auto"  -- use the latents stored in the embeddings payload (``payload["stage1_latents"]``, written by
               :func:`fetch_embeddings_with_stage1`), else ``lr_heads.npz`` next to any of ``near`` (the embeddings /
               target files). If the target was computed with the long-range shift (its meta.json says so, with a non-negligible
               shift) but no latents are found, raise: training without them would make the served H count the long-range shift
               twice. Embeddings of the current model with no latents at all only warn (the served H will add long-range shift that the
               heads were not trained with; harmless inside one material, where it is zero).
    a path / latents dict -- use it.
    False / None / "off" -- no long-range layer (heads trained alone; serve the result with ``stage1=false``).
    """
    if stage1 is None or stage1 is False or stage1 == "off":
        if hasattr(gdata, "stage1_U"):
            del gdata.stage1_U
        return None
    if stage1 == "auto" or stage1 is True:
        src = (payload or {}).get("stage1_latents") if isinstance(payload, dict) else None
        src = src or find_stage1_latents(*near)
        if src is None:
            info = target_stage1_info(*near)
            big = info and info.get("applied") and max(abs(float(info.get("U_min", 0) or 0)),
                                                        abs(float(info.get("U_max", 0) or 0))) > NEGLIGIBLE_EV
            if big:
                raise ValueError(
                    "The target Hamiltonian includes the built-in long-range shift "
                    f"(U {info.get('U_min'):+.3f} .. {info.get('U_max'):+.3f} eV) but no lr_heads.npz was found next to "
                    "it. Fetch the bundle with return_long_range=true (tw_api_call(..., extra_params="
                    "{'return_long_range': 'true'})) so the heads are trained with the long-range shift in the loop, or pass "
                    "stage1=False to train the heads alone.")
            if stage1 is True:
                raise FileNotFoundError(f"stage1=True but no {LATENTS_NAME} next to {[p for p in near if p]}")
            if str(getattr(gdata, "backbone_family", "")).upper() == "V5" and verbose:
                import warnings
                warnings.warn("Embeddings of the current model without long-range latents: the heads are trained WITHOUT the built-in "
                              "long-range layer, but the API adds it when the fine-tuned head is used. Fine inside one "
                              "material (U = 0); for interfaces fetch the embeddings with "
                              "tailwater.stage1_layer.fetch_embeddings_with_stage1 (or a project bundle with "
                              "return_long_range=true).", stacklevel=2)
            return None
    else:
        src = stage1
    U = attach_stage1(gdata, src, atoms=atoms, LM=LM)
    if verbose:
        print(f"[stage1] fixed layer after the heads: U {U.min():+.4f} .. {U.max():+.4f} eV "
              f"({os.path.basename(src) if isinstance(src, str) else 'latents in the embeddings file'})")
    return U


def fetch_embeddings_with_stage1(structure, user, password, out_file, *, api_url=None, model=None,
                                 keep_bundle: Optional[str] = None, timeout: float = 600.0) -> dict:
    """Embeddings for fine-tuning, with the built-in long-range shift stored inside the file.

    One API call (the ``project`` bundle with ``return_long_range=true``; same cost as the embeddings endpoint). The
    embeddings payload gets ``stage1_latents`` = {U_s1, positions, stage1_applied} (absent for models without the long-range shift),
    so every fine-tune that later loads ``out_file`` trains the heads with the long-range shift in the loop. Storing it inside the .pt
    keeps folder-scanning workflows from mistaking an extra .npz for a target Hamiltonian.

    Returns {"embeddings": out_file, "stage1": bool, "npz": served H path or None (only with keep_bundle)}."""
    import shutil
    import tempfile
    import torch
    from .client import tw_api_call
    tmp = keep_bundle or tempfile.mkdtemp(prefix="tw_embed_")
    os.makedirs(tmp, exist_ok=True)
    kw = dict(project=True, output_format="sparse", save_cif=False, timeout=timeout,
              extra_params={"return_long_range": "true"})
    if api_url is not None:
        kw["api_url"] = api_url
    if model is not None:
        kw["model"] = model
    try:
        paths = tw_api_call(structure, user, password, tmp, "embed", **kw)
        pkg = torch.load(paths["embeddings"], map_location="cpu", weights_only=False)
        lat = paths.get(LATENTS_NAME)
        has = bool(lat and os.path.isfile(lat))
        if has:
            z = np.load(lat, allow_pickle=False)
            pkg["stage1_latents"] = {k: np.asarray(z[k]) for k in ("U_s1", "positions", "stage1_applied") if k in z.files}
        os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
        torch.save(pkg, out_file)
        return {"embeddings": out_file, "stage1": has, "npz": paths.get("npz") if keep_bundle else None}
    finally:
        if keep_bundle is None:
            shutil.rmtree(tmp, ignore_errors=True)


def store_latents_in_embeddings(embed_path, latents_path=None) -> bool:
    """Copy the long-range shift from ``lr_heads.npz`` (default: next to ``embed_path``) into the embeddings payload
    (``stage1_latents``), so it travels with the file. Returns whether latents were stored."""
    import torch
    lat = latents_path or find_stage1_latents(embed_path)
    if not lat or not os.path.isfile(lat):
        return False
    z = np.load(lat, allow_pickle=False)
    if "U_s1" not in z.files:
        return False
    pkg = torch.load(embed_path, map_location="cpu", weights_only=False)
    pkg["stage1_latents"] = {k: np.asarray(z[k]) for k in ("U_s1", "positions", "stage1_applied") if k in z.files}
    torch.save(pkg, embed_path)
    return True
