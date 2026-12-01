"""Machine-learned interatomic potentials: calculator helpers and structure relaxation (the app's "Relax with ML
potential").

Every phonon / dielectric / e-ph workflow takes an ASE calculator, so any potential works (MACE, a DFT code,
EMT for tests). Helpers for the common MACE cases:

    calc = mace_calculator("mace-mh-1.model", head="matpes_r2scan")      # any MACE file
    calc = mh1_calculator(head="matpes_r2scan")                          # MACE-MH-1 (portable file or mace_mp)
    atoms, info = relax(atoms, calc, mode="atoms", fmax=0.005)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

__all__ = ["mace_calculator", "mh1_calculator", "calculator_from_file", "relax"]


def mace_calculator(model_path, head: Optional[str] = None, device: str = "cpu", dtype: Optional[str] = None):
    """``mace.calculators.MACECalculator`` for a model file (float64 except on MPS). Single-head models ignore
    ``head``."""
    from mace.calculators import MACECalculator
    dtype = dtype or ("float32" if device == "mps" else "float64")
    kw = dict(model_paths=str(model_path), device=device, default_dtype=dtype)
    if head:
        kw["head"] = head
    try:
        return MACECalculator(**kw)
    except TypeError:
        kw.pop("head", None)
        return MACECalculator(**kw)


def mh1_calculator(head: str = "matpes_r2scan", portable: Optional[str] = None, model: Optional[str] = None,
                   device: str = "cpu", dtype: Optional[str] = None):
    """MACE-MH-1. Uses, in order: a pickle-free portable file (``portable=`` or ``TAILWATER_MH1_PORTABLE``; loads
    under e3nn 0.6), a regular model file (``model=`` or ``TAILWATER_MH1_MODEL``, needs the e3nn version MACE-MH-1
    was built with), else ``mace_mp(model="mh-1")``. Heads: matpes_r2scan (r2SCAN), omat_pbe, mp_pbe_refit_add."""
    dtype = dtype or ("float32" if device == "mps" else "float64")
    portable = portable or os.environ.get("TAILWATER_MH1_PORTABLE")
    if portable and Path(portable).is_file():
        from ._mace_portable import calculator
        return calculator(str(portable), head=head, dtype=dtype, device=device)
    model = model or os.environ.get("TAILWATER_MH1_MODEL")
    from mace.calculators import mace_mp
    return mace_mp(model=model or "mh-1", head=head, device=device, default_dtype=dtype)


def calculator_from_file(path, device: str = "cpu"):
    """Import ``path`` (a .py file) and call its ``get_calculator(device)``, as the app's "Python calculator"."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("user_mlip", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "get_calculator"):
        raise AttributeError(f"{path} must define get_calculator(device)")
    return mod.get_calculator(device)


def relax(atoms, calc, mode: str = "atoms", fmax: float = 0.01, steps: int = 400, optimizer: str = "BFGS",
          keep_vacuum_axes: Optional[Sequence[int]] = None, max_step: Optional[float] = 0.1,
          trajectory: Optional[str] = None) -> Tuple[object, dict]:
    """Relax a structure with an ASE calculator.

    mode : "atoms" (cell fixed, e.g. an experimental lattice), "cell" (atoms + cell; never strains across vacuum
        axes, auto-detected when ``keep_vacuum_axes`` is None) or "none".

    Returns ``(relaxed Atoms copy, info)``; info has converged, steps, energies, max forces, volume change."""
    from ase import optimize
    from ase.filters import FrechetCellFilter
    from .structure import to_ase, vacuum_axes
    at = to_ase(atoms).copy()
    at.calc = calc
    e0 = float(at.get_potential_energy())
    f0 = float(np.abs(at.get_forces()).max())
    v0 = float(at.get_volume())
    info = dict(mode=mode, energy_before=e0, max_force_before=f0)
    if mode == "none":
        info.update(converged=True, steps=0, energy=e0, max_force=f0, volume_change_pct=0.0)
        return at, info
    target = at
    if mode == "cell":
        vac = list(vacuum_axes(at)) if keep_vacuum_axes is None else list(keep_vacuum_axes)
        mask = [1, 1, 1, 1, 1, 1]                           # Voigt xx yy zz yz xz xy
        for ax in vac:
            mask[ax] = 0
            for v, pair in ((3, {1, 2}), (4, {0, 2}), (5, {0, 1})):
                if ax in pair:
                    mask[v] = 0
        target = FrechetCellFilter(at, mask=mask)
    elif mode != "atoms":
        raise ValueError("mode must be 'atoms', 'cell' or 'none'")
    Opt = getattr(optimize, optimizer)
    kw = {"maxstep": float(max_step)} if (max_step and optimizer != "FIRE") else {}
    opt = Opt(target, logfile=None, trajectory=trajectory, **kw)
    ok = bool(opt.run(fmax=float(fmax), steps=int(steps)))
    info.update(converged=ok, steps=int(opt.nsteps), energy=float(at.get_potential_energy()),
                max_force=float(np.abs(at.get_forces()).max()),
                volume_change_pct=100 * (float(at.get_volume()) / v0 - 1))
    return at, info
