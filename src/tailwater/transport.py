"""Transport and optics: WannierBerri helpers and in-process KPM conductivity (the Transport & optics tab).

You keep full control of WannierBerri; these helpers do the Tailwater-specific setup correctly:

    system = to_wannierberri(hr)                         # fractional centres, hops moved with them, spin operator
    calc = wb_calculator("ahc", Efermi=np.linspace(-1, 1, 201))
    res = run_wannierberri(hr, "ahc", nk=suggest_grid(hr, "ahc", structure)["nk"])   # SI-scaled TransportResult
    res.plot()

For large systems (10^4+ orbitals) where k-space Kubo is too heavy, ``kpm_conductivity`` gives DC sigma_xx(E) and
optical Re sigma_xx(omega) from one Chebyshev expansion, without WannierBerri (benchmarked against WannierBerri on
Bi2Se3 to < 10 %).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

from .hr import as_hr, eig

__all__ = ["WB_CALCULATORS", "GRID_DEFAULTS", "to_tbmodels", "to_wannierberri", "wb_calculator", "run_wannierberri",
           "suggest_grid", "chemical_potential", "kpm_conductivity", "TransportResult"]

# key -> (module, WannierBerri class, x-axis, tensor kind, unit, scaling)
#   scaling: "cm" S/m -> S/cm; "tau1"/"tau2" multiply by tau (fs) / tau^2 and convert to per-cm; "uAV2" A/V^2 -> uA/V^2
WB_CALCULATORS: Dict[str, tuple] = {
    "dos":       ("static", "DOS", "Ef", "scalar", "states/eV/cell", None),
    "cumdos":    ("static", "CumDOS", "Ef", "scalar", "electrons/cell", None),
    "ohmic":     ("static", "Ohmic_FermiSurf", "Ef", "tensor2", "S/cm", "tau1"),
    "ahc":       ("static", "AHC", "Ef", "vector_ahc", "S/cm", "cm"),
    "shc":       ("static", "SHC", "Ef", "tensor3_shc", "(ħ/e) S/cm", "cm"),
    "hall":      ("static", "Hall_classic_FermiSurf", "Ef", "tensor3", "S/cm/T", "tau2"),
    "bcd":       ("static", "BerryDipole_FermiSurf", "Ef", "tensor2", "dimensionless", None),
    "nldrude":   ("static", "NLDrude_FermiSurf", "Ef", "tensor3", "S²/A (τ² in fs²)", "tau2raw"),
    "optcond":   ("dynamic", "OpticalConductivity", "omega", "tensor2_complex", "S/cm", "cm"),
    "eps":       ("dynamic", "OpticalConductivity", "omega", "tensor2_complex_eps", "ε(ω)", None),
    "shc_dyn":   ("dynamic", "SHC", "omega", "tensor3_complex_shc", "(ħ/e) S/cm", "cm"),
    "shift":     ("dynamic", "ShiftCurrent", "omega", "tensor3", "μA/V²", "uAV2"),
    "injection": ("dynamic", "InjectionCurrent", "omega", "tensor3", "μA/(V² s)", "uAV2"),
}

# k-spacing length (Angstrom: n_i ~ length / |a_i|), adaptive refinement iterations, tetrahedron allowed
GRID_DEFAULTS = {
    "dos": dict(length=80, adpt=0, tetra=True), "cumdos": dict(length=80, adpt=0, tetra=True),
    "ohmic": dict(length=120, adpt=0), "ahc": dict(length=150, adpt=2, tetra=True),
    "shc": dict(length=150, adpt=2, tetra=True), "hall": dict(length=120, adpt=0), "bcd": dict(length=120, adpt=0),
    "nldrude": dict(length=120, adpt=0), "optcond": dict(length=60, adpt=0), "eps": dict(length=60, adpt=0),
    "shc_dyn": dict(length=60, adpt=0), "shift": dict(length=80, adpt=0), "injection": dict(length=80, adpt=0),
    "kpm_dc": dict(length=120, adpt=0), "kpm_optical": dict(length=60, adpt=0),
}


def to_tbmodels(hr):
    """tbmodels.Model with fractional orbital centres inside the home cell and every hop moved with its orbitals
    (the conversion Berry-type quantities need; see tailwater.conventions)."""
    return as_hr(hr).to_tbmodels()


def to_wannierberri(hr, spin: Optional[bool] = None, berry: bool = True, verbose: bool = False):
    """WannierBerri ``System_R`` for a Tailwater Hamiltonian.

    ``spin=True`` attaches the analytic S_z spin operator (needed by SHC calculators; spinor basis with orbital
    index = 2 * spatial + spin). Default: on when the orbital count is even and the model has geometry."""
    hr = as_hr(hr)
    model = to_tbmodels(hr)
    if spin is None:
        spin = hr.num_wann % 2 == 0 and hr.positions is not None
    if spin:
        from .wb_helpers import wb_system_with_spin
        return wb_system_with_spin(model, berry=berry, verbose=verbose)
    from .wb_helpers import wb_system_from_tbmodels
    return wb_system_from_tbmodels(model, berry=berry)


def wb_calculator(name: str, Efermi=None, omega=None, mu: float = 0.0, eta: float = 0.1, kBT: float = 0.0,
                  tetra: bool = False, sc_eta: float = 0.04, **extra):
    """A configured WannierBerri calculator for one of :data:`WB_CALCULATORS` with Tailwater's conventions
    (SHC with ``spin_current_type="simple"``; optical ones at a single chemical potential ``mu``)."""
    from wannierberri.calculators import dynamic, static
    if name not in WB_CALCULATORS:
        raise ValueError(f"Unknown calculator {name!r}; choose from {sorted(WB_CALCULATORS)}")
    mod, cls, xaxis, kind, unit, scale = WB_CALCULATORS[name]
    if xaxis == "Ef":
        kw = dict(Efermi=np.linspace(-1, 1, 201) if Efermi is None else np.asarray(Efermi, float))
        if tetra and name in ("dos", "cumdos", "ahc", "shc"):
            kw["tetra"] = True
        if name == "shc":
            kw["kwargs_formula"] = {"spin_current_type": "simple"}
    else:
        kw = dict(Efermi=np.array([float(mu)]), omega=np.linspace(0.05, 6, 300) if omega is None else
                  np.asarray(omega, float), smr_fixed_width=float(eta))
        if kBT:
            kw["kBT"] = float(kBT)
        if cls == "ShiftCurrent":
            kw["sc_eta"] = float(sc_eta)
        if cls == "SHC":
            kw["SHC_type"] = "simple"
    kw.update(extra)
    return getattr(dynamic if mod == "dynamic" else static, cls)(**kw)


@dataclass
class TransportResult:
    calc: str
    x: np.ndarray                      # E_F (eV) or omega (eV)
    data: np.ndarray                   # (n_x, ...) SI-scaled per WB_CALCULATORS units
    unit: str
    xaxis: str
    nk: Sequence[int] = ()
    meta: dict = field(default_factory=dict)

    def component(self, *idx):
        return self.data[(slice(None),) + tuple(idx)]

    def as_dict(self):
        d = dict(calc=self.calc, x=self.x.tolist(), unit=self.unit, xaxis=self.xaxis, nk=list(self.nk),
                 meta=self.meta, shape=list(self.data.shape), complex=bool(np.iscomplexobj(self.data)))
        if np.iscomplexobj(self.data):
            d.update(re=self.data.real.tolist(), im=self.data.imag.tolist())
        else:
            d["re"] = self.data.tolist()
        return d

    def save(self, path, **kw):
        from .results import save_result
        return save_result(path, "wb" if not self.calc.startswith("kpm") else "kpm", self.as_dict(), **kw)

    def plot(self, ax=None, components=None, part="real"):
        """Plot selected tensor components (default: diagonal / all for vectors)."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3.5))
        D = self.data
        if D.ndim == 1:
            comps = [()]
        elif components is not None:
            comps = [tuple(c) for c in components]
        elif D.ndim == 3:
            comps = [(i, i) for i in range(3)]
        else:
            comps = [tuple(i) for i in np.ndindex(*D.shape[1:])][:9]
        for c in comps:
            y = D[(slice(None),) + c]
            y = y.imag if part == "imag" else y.real
            ax.plot(self.x, y, label="".join("xyz"[i] for i in c) or self.calc)
        ax.set_xlabel("E_F (eV)" if self.xaxis == "Ef" else "ħω (eV)")
        ax.set_ylabel(f"{self.calc} ({self.unit})")
        ax.legend(fontsize=8)
        return ax


def chemical_potential(hr, mesh: int = 6, vacuum_axes=()) -> tuple:
    """(mu, gap): mid-gap for an insulator at the model's own filling, else (0, 0) (E_F)."""
    from .conventions import kmesh
    from .hr import default_electrons
    hr = as_hr(hr)
    n = default_electrons(hr, mesh=4, vacuum_axes=vacuum_axes)
    E = eig(hr, kmesh(mesh, vacuum_axes))
    if 0 < n < E.shape[1]:
        vbm, cbm = E[:, n - 1].max(), E[:, n].min()
        if cbm - vbm > 0.05:
            return float(0.5 * (vbm + cbm)), float(cbm - vbm)
    return 0.0, 0.0


def suggest_grid(hr, calc: str, structure=None, vacuum_axes=None) -> dict:
    """The desktop app's default k-grid and parameters for a calculator: ``{nk, adpt, mu, gap, ...}``."""
    hr = as_hr(hr)
    d = GRID_DEFAULTS[calc]
    cell = np.asarray(hr.cell if hr.cell is not None else structure.cell, float)
    abc = np.linalg.norm(cell, axis=1)
    if vacuum_axes is None:
        from .structure import vacuum_axes as _vac
        vacuum_axes = _vac(structure) if structure is not None else []
    nk = [1 if i in vacuum_axes else int(min(96, max(4, np.ceil(d["length"] / x)))) for i, x in enumerate(abc)]
    mu, gap = chemical_potential(hr, vacuum_axes=vacuum_axes)
    out = dict(nk=nk, adpt=d["adpt"], mu=round(mu, 3), gap=round(gap, 3), tetra=bool(d.get("tetra", False)))
    xaxis = WB_CALCULATORS[calc][2] if calc in WB_CALCULATORS else ("Ef" if calc == "kpm_dc" else "omega")
    if xaxis == "Ef":
        out.update(Efermi=(-1.0, 1.0, 201))
    else:
        out.update(omega=(0.05, round(max(6.0, gap + 5.0), 1), 300), eta=0.1)
    return out


def _fft_grid(nk):
    nfft = [max(1, min(n, max(2, n // 2))) for n in nk]
    for i in range(3):
        while nk[i] % nfft[i]:
            nfft[i] -= 1
    return nfft


def _wb_run(wb, system, grid, calculators, adpt=0):
    """wannierberri.run with only the keyword arguments this WannierBerri version accepts."""
    import inspect
    kw = dict(grid=grid, calculators=calculators, adpt_num_iter=int(adpt), dump_results=False,
              print_Kpoints=False)
    params = inspect.signature(wb.run).parameters
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kw = {k: v for k, v in kw.items() if k in params}
    return wb.run(system, **kw)


def run_wannierberri(hr, calc: str, nk=(12, 12, 12), Efermi=None, omega=None, mu: float = 0.0, eta: float = 0.1,
                     kBT: float = 0.0, tau_fs: float = 10.0, adpt: int = 0, tetra: bool = False,
                     sc_eta: float = 0.04, system=None, **extra) -> TransportResult:
    """Run one WannierBerri calculator on a Tailwater Hamiltonian and return SI-scaled results
    (the desktop app's Transport tab, in-process). ``tau_fs`` sets the relaxation time for the Boltzmann
    calculators (ohmic, hall, nldrude). ``eps`` returns the dielectric function 1 + i sigma / (eps0 omega)."""
    import wannierberri as wb
    from scipy.constants import elementary_charge as e_, epsilon_0, hbar
    mod, cls, xaxis, kind, unit, scale = WB_CALCULATORS[calc]
    if system is None:
        system = to_wannierberri(hr, spin="shc" in kind)
    nk = [int(x) for x in nk]
    grid = wb.Grid(system, NK=nk, NKFFT=_fft_grid(nk))
    calculator = wb_calculator(calc, Efermi=Efermi, omega=omega, mu=mu, eta=eta, kBT=kBT, tetra=tetra,
                               sc_eta=sc_eta, **extra)
    res = _wb_run(wb, system, grid, {"r": calculator}, adpt)
    data = np.asarray(res.results["r"].data)
    if xaxis == "omega":
        data = data[0]
        x = np.asarray(calculator.omega if hasattr(calculator, "omega") else omega, float)
    else:
        x = np.asarray(calculator.Efermi if hasattr(calculator, "Efermi") else Efermi, float)
    tau = float(tau_fs)
    if scale == "cm":
        data = data / 100.0
    elif scale == "tau1":
        data = data * tau / 100.0
    elif scale == "tau2":
        data = data * tau ** 2 / 100.0
    elif scale == "tau2raw":
        data = data * tau ** 2
    elif scale == "uAV2":
        data = data * 1e6
    if kind == "tensor2_complex_eps":
        den = (epsilon_0 * x * e_ / hbar)[:, None, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            data = np.eye(3)[None] + 1j * data / den
    return TransportResult(calc, x, data, unit, xaxis, nk, dict(mu=mu, eta=eta, kBT=kBT, tau_fs=tau, adpt=adpt))


def kpm_conductivity(hr, kind: str = "dc", nk: int = 4, moments: int = 1024, probes: Optional[int] = None,
                     energies=(-1.0, 1.0, 201), omega=None, mu: float = 0.0, eta: float = 0.1, axis: int = 0,
                     progress=None) -> TransportResult:
    """KPM longitudinal conductivity sigma_aa (``axis`` a = 0, 1, 2) in S/cm.

    kind "dc": Kubo-Greenwood sigma(E_F) on ``energies=(emin, emax, n)``; "optical": Re sigma(omega) at chemical
    potential ``mu``. ``probes``: None = auto (exact trace up to 600 orbitals, else 12 random vectors), 0 = exact,
    n = stochastic. Needs orbital positions and a cell. For one big supercell use ``nk=1`` (Gamma)."""
    from . import kpm_transport as KT
    hr = as_hr(hr)
    if hr.positions is None or hr.cell is None:
        raise ValueError("KPM conductivity needs orbital positions and a cell in the Hamiltonian.")
    if kind == "optical":
        om = np.linspace(0.05, 6.0, 300) if omega is None else np.asarray(omega, float)
        x, sig = KT.conductivity(hr, kind="optical", nk=nk, NC=int(moments), probes=probes, axis=axis, omega=om,
                                 mu_chem=float(mu), eta=float(eta), progress=progress or (lambda *_: None))
        return TransportResult("kpm_optical", np.asarray(x), np.asarray(sig), "S/cm", "omega", [nk] * 3,
                               dict(moments=moments, probes=probes, mu=mu, eta=eta, axis=axis))
    x, sig = KT.conductivity(hr, kind="dc", nk=nk, NC=int(moments), probes=probes, axis=axis,
                             energies=tuple(energies), eta=float(eta) or 0.05, progress=progress or (lambda *_: None))
    return TransportResult("kpm_dc", np.asarray(x), np.asarray(sig), "S/cm", "Ef", [nk] * 3,
                           dict(moments=moments, probes=probes, eta=eta, axis=axis))
