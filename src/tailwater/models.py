"""Tailwater Hamiltonian models: the registry behind the "model" option of ``tailwater.Client`` and the desktop
app's Model tab.

    tailwater.list_models()                 # [ModelInfo(display="Tailwater", ...), ModelInfo(display="V4.0", ...)]
    tailwater.get_model("tailwater")        # case / space insensitive
    client = tailwater.Client()             # model defaults to DEFAULT_MODEL, the current Tailwater model

New releases are added here (one ``ModelInfo`` each); ``DEFAULT_MODEL`` names the one used when nothing is chosen.
This package always sends the model name: the server's own default for requests without one stays V4.0, so that
older packages see no change.
The ``name`` is the identifier the API receives (``?model=<name>``); ``display`` is what users see.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

__all__ = ["ModelInfo", "MODELS", "DEFAULT_MODEL", "list_models", "get_model", "model_name"]


@dataclass(frozen=True)
class ModelInfo:
    name: str                          # identifier sent to the API (``?model=``)
    display: str                       # human-readable name, e.g. "Tailwater"
    released: str                      # YYYY-MM
    summary: str
    basis: str = "26 spinor slots per atom (s, p, d, s′, p′; spin-orbit included)"
    energy_zero: str = "E_F for metals, VBM for gapped systems"
    head_family: str = ""              # fine-tuned heads must come from this backbone family
    local_checkpoint: str = ""         # file name of the backbone the desktop app runs locally ("" = cloud only)
    notes: List[str] = field(default_factory=list)
    aliases: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


MODELS: Dict[str, ModelInfo] = {
    "SANJUAN": ModelInfo(
        name="SANJUAN",
        display="Tailwater",
        released="2026-11",
        summary="Current Tailwater model: Wannier Hamiltonians with spin-orbit coupling for elements across the "
                "periodic table, trained on DFT Wannier targets and refined on DFT eigenvalues.",
        head_family="V5",
        local_checkpoint="cand_cuGamma_ro300fd.pth",
        notes=["Successor of the V4.x models.",
               "Every Hamiltonian carries a built-in long-range (band-alignment) correction; a no-op in bulk crystals.",
               "Fine-tuned heads made on V4.x backbones do not apply to it."],
        aliases=["TAILWATER", "LATEST", "SAN JUAN", "V5"],
    ),
    "V4.0": ModelInfo(
        name="V4.0",
        display="V4.0",
        released="2026-09",
        summary="The previous Tailwater model (served from 2026-09 until 2026-11). Requests that name no "
                "model, e.g. from tailwater 0.13 and older, still get it.",
        basis="26 spinor slots for Na Mg K Ca Co Ni Cu Zn Rh Pd Ag Cd Ir Pt Au Hg, 18 for other elements "
              "(s, p, d; spin-orbit included)",
        head_family="V4",
        notes=["Cloud only.", "No built-in long-range correction.",
               "Fine-tuned heads made on V4.0 apply only to it."],
        aliases=["V4", "V4.0 FT18"],
    ),
}

DEFAULT_MODEL = "SANJUAN"


def _norm(s: str) -> str:
    return str(s).strip().upper().replace("-", " ").replace("_", " ")


def get_model(name: Optional[str] = None) -> ModelInfo:
    """Registry entry for ``name`` (identifier, display name or alias; case and spacing ignored); None gives the
    default. Raises KeyError for an unknown model."""
    if name is None or str(name).strip() == "":
        return MODELS[DEFAULT_MODEL]
    key = _norm(name)
    for m in MODELS.values():
        if key in {_norm(m.name), _norm(m.display), *(_norm(a) for a in m.aliases)}:
            return m
    raise KeyError(f"Unknown model {name!r}; available: {', '.join(m.display for m in MODELS.values())}")


def model_name(name: Optional[str] = None) -> str:
    """The identifier the API expects for ``name``. Unknown names pass through unchanged, so a model the server
    offers before this package lists it can still be requested."""
    try:
        return get_model(name).name
    except KeyError:
        return str(name).strip()


def list_models() -> List[ModelInfo]:
    """Available models, default first."""
    return sorted(MODELS.values(), key=lambda m: (m.name != DEFAULT_MODEL, m.released), reverse=False)
