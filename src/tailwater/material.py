"""``Material``: a structure plus its named Hamiltonians and a working folder — the desktop app's material tab as an
object. Every method is a thin call into the module-level functions, so nothing here is required.

    mat = Material.from_file("TiO2.cif", client=tw.Client(), workdir="runs/TiO2")
    mat.compute()                                  # mat.h["raw"]  (one API call, cached)
    mat.long_range()                               # mat.h["long_range"]
    mat.bands(project="element").plot()
    mat.dos(mesh=16).plot(); mat.effective_masses().summary()
    mat.derive_supercell([[2, 0, 0], [0, 2, 0], [0, 0, 1]])   # new Material (exact H surgery)
    mat.dielectric(phonons=ph)                      # DielectricResult

``which=`` selects the Hamiltonian ("raw" by default, else the most recently added variant you name). Results are
saved to ``workdir/results`` when ``autosave=True``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

__all__ = ["Material"]


class Material:
    def __init__(self, structure, client=None, workdir: Optional[str] = None, name: Optional[str] = None,
                 autosave: bool = False):
        from .structure import canonical, to_ase
        self.structure = canonical(structure)
        self.atoms = to_ase(self.structure)
        self.client = client
        self.name = name or self.structure.composition.reduced_formula
        self.workdir = Path(workdir) if workdir else None
        if self.workdir:
            self.workdir.mkdir(parents=True, exist_ok=True)
        self.autosave = autosave
        self.h: Dict[str, object] = {}
        self.results: Dict[str, object] = {}

    def __repr__(self):
        return (f"Material({self.name}, {len(self.structure)} atoms, Hamiltonians: "
                f"{', '.join(f'{k} ({v.num_wann} orb)' for k, v in self.h.items()) or 'none'})")

    # ---- construction ----
    @classmethod
    def from_file(cls, path, **kw):
        from .structure import to_pymatgen
        return cls(to_pymatgen(path), name=kw.pop("name", Path(path).stem), **kw)

    @property
    def hr(self):
        """The raw Hamiltonian (``h["raw"]``)."""
        return self.h.get("raw")

    def _h(self, which):
        if which not in self.h:
            raise KeyError(f"No Hamiltonian {which!r} yet (have: {sorted(self.h)}). Call compute() first.")
        return self.h[which]

    def _client(self):
        if self.client is None:
            from .api import Client
            self.client = Client()
        return self.client

    def _save(self, kind, res):
        if self.autosave and self.workdir is not None:
            from .results import save_result
            try:
                if hasattr(res, "as_dict"):                  # the package's result envelope (app-readable)
                    save_result(self.workdir, kind, res.as_dict(), material=self.name)
                elif hasattr(res, "save"):
                    res.save(self.workdir)
            except Exception as e:                           # a failed save must not fail the calculation
                import warnings
                warnings.warn(f"could not save the {kind} result: {e}")
        self.results[kind] = res
        return res

    def compute(self, head: Optional[str] = None, **kw):
        """Raw Hamiltonian from the API (or ``h["finetuned"]`` with ``head=``)."""
        hr = self._client().compute(self.structure, head=head, workdir=str(self.workdir) if self.workdir else None,
                                    **kw)
        self.h["finetuned" if head else "raw"] = hr
        return hr

    def load(self, path, which: str = "raw"):
        """Use an existing H(R) file (.npz / .hdf5 / _hr.dat) as ``which``."""
        from .hr import as_hr
        self.h[which] = as_hr(path)
        return self.h[which]

    # ---- analyses ----
    def assess(self):
        from .structure import assess_long_range
        return assess_long_range(self.structure)

    def kpath(self):
        from .structure import kpath
        return kpath(self.structure)

    def bands(self, which="raw", **kw):
        from .bands import band_structure
        return self._save("bands", band_structure(self._h(which), structure=self.structure,
                                                  label=kw.pop("label", which), **kw))

    def dos(self, which="raw", mesh=None, **kw):
        from .bands import dos
        from .structure import default_kmesh, vacuum_axes
        vac = vacuum_axes(self.structure)
        mesh = mesh if mesh is not None else default_kmesh(self.structure, vacuum_axes_=vac)
        return self._save("dos", dos(self._h(which), mesh=mesh, structure=self.structure, vacuum_axes=vac,
                                     label=kw.pop("label", which), **kw))

    def effective_masses(self, which="raw", **kw):
        from .masses import effective_masses
        return self._save("masses", effective_masses(self._h(which), structure=self.structure, **kw))

    def fermi_surface(self, which="raw", **kw):
        from .fermi_surface import fermi_surface
        return self._save("fermi", fermi_surface(self._h(which), structure=self.structure, **kw))

    def cohp(self, which="raw", **kw):
        from .cohp import cohp
        return self._save("bonding", cohp(self._h(which), structure=self.structure, **kw))

    def ldos(self, which="raw", **kw):
        from .ldos import local_dos
        kw.setdefault("plot", False)
        return self._save("ldos", local_dos(self._h(which), structure=self.structure, **kw))

    def surface(self, miller, which="raw", method="gf", setting="conventional", **kw):
        """Surface spectral function along the automatic surface path (``method`` "gf" Lopez-Sancho with
        ``energies=[...]``, "kpm" with ``LZ=`` and ``energies=(emin, emax)``) or a Fermi-arc map ("arc", with
        ``energy=``, ``Nx=``, ``Ny=``)."""
        from .structure import surface_frame
        from .wannier_wizard import FermiArcMap, SurfaceGreensFunction, SurfaceSpectralDensity
        fr = surface_frame(self.structure, miller, setting)
        M = np.asarray(fr["matrix"])
        hr = self._h(which)
        if method == "arc":
            res = FermiArcMap(hr, surface=M, **kw).run()
        else:
            kp = [n["k"] for n in fr["path"]]
            labels = [n["label"] for n in fr["path"]]
            cls = SurfaceGreensFunction if method == "gf" else SurfaceSpectralDensity
            res = cls(hr, surface=M, k_path=kp, k_labels=labels, **kw).run()
        return self._save("surface", res)

    def transport(self, calc, which="raw", **kw):
        """A WannierBerri calculator (``tailwater.transport.WB_CALCULATORS``) or "kpm_dc" / "kpm_optical"."""
        from . import transport as T
        hr = self._h(which)
        if calc in ("kpm_dc", "kpm_optical"):
            return self._save("wannierberri", T.kpm_conductivity(hr, kind=calc.split("_")[1], **kw))
        if "nk" not in kw:
            kw["nk"] = T.suggest_grid(hr, calc, self.structure)["nk"]
        return self._save("wannierberri", T.run_wannierberri(hr, calc, **kw))

    def negf_device(self, which="raw", **kw):
        from .negf import Device
        return Device(self._h(which), structure=self.structure, **kw)

    # ---- corrections that add Hamiltonians ----
    def long_range(self, which="raw", latents=None, **kw):
        from .long_range_auto import auto
        r = auto(self._h(which), self.atoms, latents=latents, **kw)
        if r.result.applied:
            self.h["long_range"] = r.hr
        self.results["long_range"] = r
        return r

    def hubbard(self, U, which="raw", **kw):
        from .hubbard import run
        r = run(self._h(which), structure=self.structure, U=U, **kw)
        if r.converged:
            self.h["hubbard"] = r.hr
        return self._save("hubbard", r)

    def subspace(self, e_lo, e_hi, **kw):
        """Downfold onto an energy window (subspace projection of the output heads); needs the ``[ml]`` extra and a
        project bundle (one API call). Adds ``h["projected"]``."""
        import tempfile
        from .client import tw_api_call
        from .finetune_heads import subspace_projection
        c = self._client()
        c._require_credentials()
        d = Path(self.workdir or tempfile.mkdtemp()) / "subspace"
        paths = tw_api_call(self.structure, c.user, c.password, str(d), "project", project=True,
                            api_url=c.api_url, model=c.model,
                            extra_params={"return_long_range": "true"})   # lr_heads.npz: long-range layer in training
        out = subspace_projection(kw.pop("start_lr", 1e-3), kw.pop("end_lr", 1e-5), kw.pop("num_epochs", 200),
                                  (float(e_lo), float(e_hi)), kw.pop("decay_sigma", 1.0), kw.pop("device", "cpu"),
                                  str(d / "projected"), paths["embeddings"], paths.get("graph_output"),
                                  hr_npz_path=paths.get("npz"), **kw)
        self.results["subspace"] = out
        return out

    # ---- derived materials ----
    def derive_supercell(self, M, open_axes=(), vacuum=15.0, which="raw"):
        """Supercell (rows of ``M`` in units of this cell) with optional open boundaries — exact H(R) surgery;
        returns a new Material carrying the tiled Hamiltonian as ``h["raw"]``."""
        from . import finite
        at, hr, _info = finite.build(self.atoms, np.asarray(M, int), open_axes=open_axes, vacuum=vacuum,
                                     hr=self.h.get(which))
        m = Material(at, client=self.client, name=f"{self.name}_sc")
        if hr is not None:
            m.h["raw"] = hr
        return m

    def derive_defects(self, remove=(), shifts=None, anderson=None, which="raw"):
        """Vacancies (``remove`` atom indices), on-site shifts {atom: eV} and Anderson disorder
        ``dict(W=..., seed=..., species=...)`` applied to the Hamiltonian directly (no new API call)."""
        from . import finite
        at, hr = self.atoms, self.h.get(which)
        if remove:
            at, hr = finite.remove_atoms(at, hr, list(remove))
        if shifts and hr is not None:
            hr = finite.shift_onsite(hr, at, shifts)
        if anderson and hr is not None:
            hr, _v = finite.anderson(hr, at, **anderson)
        m = Material(at, client=self.client, name=f"{self.name}_defect")
        if hr is not None:
            m.h["raw"] = hr
        return m

    def derive_substitution(self, changes=None, additions=None):
        """Substitutions {atom: element} / interstitials [(element, frac)]: structure-only; the returned Material
        needs ``compute()`` (a new API call)."""
        from . import finite
        at = self.atoms
        if changes:
            at = finite.substitute(at, changes)
        if additions:
            at = finite.add_atoms(at, additions)
        return Material(at, client=self.client, name=f"{self.name}_mod")

    # ---- many-geometry workflows ----
    def dielectric(self, phonons=None, **kw):
        from .dielectric import static
        st = phonons.structure() if phonons is not None else self.structure
        return self._save("dielectric", static(st, self._client(), phonons=phonons, **kw))

    def born_charges(self, **kw):
        from .dielectric import born_charges
        return self._save("born", born_charges(self.structure, self._client(), **kw))

    def eph(self, phonons, **kw):
        from .eph import run
        return self._save("eph_fd", run(self.structure, self._client(), phonons, **kw))
