"""Load a pickle-free MACE model (JSON config + tensor-only state dict) in the app's own environment.

MACE-MH-1 is distributed as a pickled module built with e3nn 0.4.4; the app runs e3nn 0.6, whose code-generated
modules cannot unpickle it. The portable file is made once in an e3nn-0.4.4 environment
(packaging/make_mh1_portable.py); here the same ScaleShiftMACE is rebuilt from its config and the weights are
loaded with weights_only=True, so no code is ever unpickled.
"""
import importlib
import json

import numpy as np
import torch

_ALLOWED_MODULES = ("mace.", "torch.nn.functional", "e3nn.")


def _resolve(dotted):
    mod, _, name = dotted.rpartition(".")
    if not mod.startswith(_ALLOWED_MODULES) and mod != "torch.nn.functional":
        raise ValueError(f"refusing to import {dotted!r} from a model config")
    return getattr(importlib.import_module(mod), name)


def _decode(v):
    from e3nn import o3
    if isinstance(v, dict):
        if "__class__" in v:
            return _resolve(v["__class__"])
        if "__func__" in v:
            return _resolve(v["__func__"])
        if "__irreps__" in v:
            return o3.Irreps(v["__irreps__"])
        if "__array__" in v:
            return np.asarray(v["__array__"])
    return v


def load_portable(path, dtype="float64", device="cpu"):
    from mace import modules
    d = torch.load(path, map_location="cpu", weights_only=True)
    if d.get("format") != "tailwater-mace-portable-1":
        raise ValueError(f"{path} is not a portable MACE file")
    cfg = {k: _decode(v) for k, v in json.loads(d["config"]).items()}
    cfg.update(d.get("overrides") and json.loads(d["overrides"]) or {})
    cls = getattr(modules, d["cls"])
    torch.set_default_dtype(torch.float64 if dtype == "float64" else torch.float32)
    model = cls(**cfg)
    sd = dict(d["state_dict"])
    have = set(model.state_dict())
    for k in [k for k in sd if k not in have and ".equivariant_nonlin.mul." in k]:
        # e3nn 0.4.4 Gate buffers that 0.6 no longer registers; they carry no learned weights (empty weight,
        # all-ones output mask). Anything else unexpected still fails below.
        v = sd[k]
        if (k.endswith(".weight") and v.numel() == 0) or (k.endswith(".output_mask") and bool(torch.all(v == 1))):
            sd.pop(k)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"portable MACE weights do not match the rebuilt model: missing {missing[:5]}, "
                           f"unexpected {unexpected[:5]}")
    model = model.to(dtype=torch.float64 if dtype == "float64" else torch.float32, device=device).eval()
    return model


def calculator(path, head="omat_pbe", dtype="float64", device="cpu"):
    """ASE calculator for a portable MACE file (MACECalculator accepts a model object via `models`)."""
    from mace.calculators import MACECalculator
    model = load_portable(path, dtype=dtype, device=device)
    return MACECalculator(models=[model], device=device, default_dtype=dtype, head=head)
