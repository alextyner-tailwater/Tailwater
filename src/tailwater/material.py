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


def _surface_path_nodes(path):
    """Custom surface path -> (k-points with k3 = 0, labels). See :meth:`Material.surface`."""
    kp, labels = [], []
    for i, n in enumerate(path):
        if isinstance(n, dict):
            lbl, k = n.get("label", ""), n["k"]
        elif len(n) == 2 and isinstance(n[0], str):
            lbl, k = n
        else:
            lbl, k = "", n
        k = [float(x) for x in k]
        if len(k) == 3 and abs(k[2]) > 1e-12:
            raise ValueError(f"surface k-point {i} ({lbl!r}) has k3 = {k[2]}; surface paths lie in the k3 = 0 plane")
        if len(k) not in (2, 3):
            raise ValueError(f"surface k-point {i} ({lbl!r}) needs two fractional coordinates (k1, k2)")
        kp.append([k[0], k[1], 0.0])
        labels.append(str(lbl))
    if len(kp) < 2:
        raise ValueError("A custom surface path needs at least two k-points.")
    return kp, labels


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
        kw.setdefault("workdir", str(self.workdir) if self.workdir else None)
        hr = self._client().compute(self.structure, head=head, **kw)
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
        """Band structure (:func:`tailwater.bands.band_structure`). ``path="auto"`` or your own nodes
        ``[{label, k, jump}]``; ``density`` (points per 1/Å) or the desktop app's ``density_scale``; ``project`` as a
        name ("element", "shell", "atom", "atoms" with ``atoms=``) or the app's ``{"by": ..., "atoms": [...]}``."""
        from .bands import band_structure
        _alias(kw, nodes="path")
        if isinstance(kw.get("project"), dict) and kw["project"].get("by") in (None, "", "none"):
            kw["project"] = None
        return self._save("bands", band_structure(self._h(which), structure=self.structure,
                                                  label=kw.pop("label", which), **kw))

    def dos(self, which="raw", mesh=None, **kw):
        """Density of states (:func:`tailwater.bands.dos`). The desktop app's names work too: ``kmesh``, ``engine``,
        ``kpm_nc``, ``kpm_nv``. ``vacuum_axes`` defaults to the vacuum directions found in the structure."""
        from .bands import dos
        from .structure import default_kmesh, vacuum_axes
        _alias(kw, kmesh="mesh", engine="method", kpm_nc="kpm_moments", kpm_nv="kpm_vectors")
        mesh = kw.pop("mesh", mesh)
        vac = kw.pop("vacuum_axes", None)
        vac = vacuum_axes(self.structure) if vac is None else vac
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
        """Bonding analysis (:func:`tailwater.cohp.cohp`); ``emin``/``emax`` set ``energy_range``."""
        from .cohp import cohp
        _range(kw, "energy_range")
        return self._save("bonding", cohp(self._h(which), structure=self.structure, **kw))

    def ldos(self, which="raw", **kw):
        """Real-space DOS (:func:`tailwater.ldos.local_dos`). The desktop app's names work too: ``emin``/``emax``,
        ``kmesh``, ``engine``, ``kpm_nc``, ``kpm_nv``; the app resolves per atom, i.e. ``by="atom"``."""
        from .ldos import local_dos
        _alias(kw, kmesh="k_mesh", engine="method", kpm_nc="NC", kpm_nv="NV")
        _range(kw, "energies")
        kw.setdefault("plot", False)
        return self._save("ldos", local_dos(self._h(which), structure=self.structure, **kw))

    def surface(self, miller, which="raw", method="gf", setting="conventional", path=None, **kw):
        """Surface spectral function along a surface k-path (``method`` "gf" Lopez-Sancho or "kpm" slab DOS with
        ``LZ=``) or a Fermi-arc map ("arc", with ``energy=`` and ``nk=`` or ``Nx=``/``Ny=``).

        Energies: ``energies=`` (a grid for "gf"; a grid or ``(emin, emax)`` for "kpm"), or ``emin``/``emax``/
        ``n_energies`` as in the desktop app (default -2..2 eV, 201 points). The app's names ``layers``, ``moments``,
        ``probes``, ``iterations``, ``eta`` and ``n_path`` work too.

        ``path`` sets the k-path (default: the automatic one from :func:`tailwater.surface_frame`). Points are
        fractional (k1, k2) in the surface cell's reciprocal basis, as in the desktop app's custom path, given as
        ``[("Γ", (0, 0)), ("X", (0.5, 0)), ...]``, ``[{"label": "Γ", "k": [0, 0]}, ...]`` or plain ``[(0, 0), ...]``
        (no labels). ``k_path=`` / ``k_labels=`` are accepted too. ``N_path`` sets the number of points."""
        from .structure import surface_frame
        from .wannier_wizard import FermiArcMap, SurfaceGreensFunction, SurfaceSpectralDensity
        fr = surface_frame(self.structure, miller, setting)
        M = np.asarray(fr["matrix"])
        hr = self._h(which)
        _alias(kw, iterations="NN", eta="eps", n_path="N_path", layers="LZ", moments="NC", probes="NV")
        if method == "arc":
            nk = kw.pop("nk", None)
            if nk is not None:
                kw.setdefault("Nx", int(nk)); kw.setdefault("Ny", int(nk))
            kw.setdefault("energy", 0.0)
            res = FermiArcMap(hr, surface=M, **kw).run()
        elif method in ("gf", "kpm"):
            emin, emax, ne = kw.pop("emin", None), kw.pop("emax", None), kw.pop("n_energies", None)
            if "energies" not in kw:
                kw["energies"] = np.linspace(-2.0 if emin is None else float(emin), 2.0 if emax is None else float(emax),
                                             201 if ne is None else int(ne))
            if path is None and "k_path" in kw:
                path = list(zip(kw.pop("k_labels", None) or [""] * len(kw["k_path"]), kw.pop("k_path")))
            kw.pop("k_labels", None)
            if path is None:
                kp = [n["k"] for n in fr["path"]]
                labels = [n["label"] for n in fr["path"]]
            else:
                kp, labels = _surface_path_nodes(path)
            if method == "kpm":
                kw.setdefault("LZ", 20)
            cls = SurfaceGreensFunction if method == "gf" else SurfaceSpectralDensity
            res = cls(hr, surface=M, k_path=kp, k_labels=labels, **kw).run()
        else:
            raise ValueError(f"method must be 'gf', 'kpm' or 'arc'; got {method!r}")
        return self._save("surface", res)

    def transport(self, calc, which="raw", **kw):
        """A WannierBerri calculator (``tailwater.transport.WB_CALCULATORS``) or KPM conductivity ("kpm_dc" /
        "kpm_optical", or the desktop app's "kpm_cond" / "kpm_optcond"). The app's ``emin``/``emax``/``n_e``,
        ``wmin``/``wmax``/``n_w`` and, for KPM, ``kpm_nc``/``kpm_nv`` work too."""
        from . import transport as T
        hr = self._h(which)
        calc = {"kpm_cond": "kpm_dc", "kpm_optcond": "kpm_optical"}.get(calc, calc)
        e = (kw.pop("emin", None), kw.pop("emax", None), kw.pop("n_e", None))
        w = (kw.pop("wmin", None), kw.pop("wmax", None), kw.pop("n_w", None))
        if calc in ("kpm_dc", "kpm_optical"):
            _alias(kw, kpm_nc="moments", kpm_nv="probes")
            if np.ndim(kw.get("nk", 0)) > 0:          # the app's [n1, n2, n3] -> one cubic mesh, 2..6
                kw["nk"] = max(2, min(6, int(round(float(np.mean(kw["nk"]))))))
            if any(v is not None for v in e):
                kw.setdefault("energies", (-1.0 if e[0] is None else e[0], 1.0 if e[1] is None else e[1],
                                           201 if e[2] is None else int(e[2])))
            if any(v is not None for v in w):
                kw.setdefault("omega", np.linspace(0.05 if w[0] is None else w[0], 6.0 if w[1] is None else w[1],
                                                   300 if w[2] is None else int(w[2])))
            return self._save("wannierberri", T.kpm_conductivity(hr, kind=calc.split("_")[1], **kw))
        if any(v is not None for v in e):
            kw.setdefault("Efermi", np.linspace(-1.0 if e[0] is None else e[0], 1.0 if e[1] is None else e[1],
                                                201 if e[2] is None else int(e[2])))
        if any(v is not None for v in w):
            kw.setdefault("omega", np.linspace(0.05 if w[0] is None else w[0], 6.0 if w[1] is None else w[1],
                                               300 if w[2] is None else int(w[2])))
        if "nk" not in kw:
            kw["nk"] = T.suggest_grid(hr, calc, self.structure)["nk"]
        return self._save("wannierberri", T.run_wannierberri(hr, calc, **kw))

    def negf_device(self, which="raw", **kw):
        from .negf import Device
        kw.setdefault("structure", self.structure)
        return Device(self._h(which), **kw)

    # ---- corrections that add Hamiltonians ----
    def long_range(self, which="raw", latents=None, **kw):
        """Long-range report and correction (:func:`tailwater.long_range_auto.auto`): ``alignment``, ``dipole``,
        ``polar`` = "auto" | "on" | "off". Uses the per-atom long-range values when the Hamiltonian came from
        ``Client(return_long_range=True)`` (as the desktop app does); otherwise it falls back to physics + rules."""
        from .long_range_auto import auto
        hr = self._h(which)
        if latents is None and not (getattr(hr, "meta", None) or {}).get("long_range_latents"):
            import warnings
            warnings.warn("This Hamiltonian has no long-range latents, so the long-range report uses physics + rules "
                          "only. Compute it with Client(return_long_range=True) to match the desktop app.")
        r = auto(hr, self.atoms, latents=latents, **kw)
        if r.result.applied:
            self.h["long_range"] = r.hr
        self.results["long_range"] = r
        return r

    def hubbard(self, U=None, which="raw", **kw):
        """Static Hubbard U / U + V (:func:`tailwater.hubbard.run`). The desktop app's names work too: ``u_eff``
        (= ``U``), ``nelectrons``, ``v_pairs`` (= ``V``). ``restart=True`` continues from the last Hubbard result on
        this Material (or pass ``initial=`` / ``initial_potentials=``). ``vacuum_axes`` defaults to the structure's."""
        from .hubbard import run
        from .structure import vacuum_axes
        _alias(kw, nelectrons="n_electrons", v_pairs="V")
        U = kw.pop("u_eff", U)
        if U is None:
            raise TypeError("hubbard() needs U (e.g. U={'Ni': 6.0})")
        kw.setdefault("vacuum_axes", vacuum_axes(self.structure))
        if kw.pop("restart", False):
            prev = self.results.get("hubbard")
            if prev is None:
                raise ValueError("restart=True needs an earlier hubbard() result on this Material.")
            st = getattr(prev, "state", None)
            if st is not None and "p" in st:
                kw.setdefault("initial", (st["p"], st["t"]))
            elif getattr(prev, "potentials", None) is not None:
                kw.setdefault("initial_potentials", prev.potentials)
        if not kw.get("V"):
            kw.pop("V", None)
        r = run(self._h(which), structure=self.structure, U=U, **kw)
        if r.converged:
            self.h["hubbard"] = r.hr
        return self._save("hubbard", r)

    def subspace(self, e_lo, e_hi, **kw):
        """Downfold onto an energy window (subspace projection of the output heads); needs the ``[ml]`` extra and a
        project bundle (one API call). Defaults follow the desktop app (100 epochs, decay_sigma 0.5 eV); ``kgrid_n``,
        ``eig_weight``, ``h_mse_weight`` pass through. Adds ``h["projected"]`` and returns the checkpoint path."""
        import tempfile
        from .client import tw_api_call
        from .finetune_heads import subspace_projection
        from .hr import as_hr
        c = self._client()
        c._require_credentials()
        d = Path(self.workdir or tempfile.mkdtemp()) / "subspace"
        paths = tw_api_call(self.structure, c.user, c.password, str(d), "project", project=True,
                            api_url=c.api_url, model=c.model,
                            extra_params={"return_long_range": "true"})   # lr_heads.npz: long-range layer in training
        out_dir = d / "projected"
        kw.setdefault("h_mse_weight", 0.001)
        out = subspace_projection(kw.pop("start_lr", 1e-3), kw.pop("end_lr", 1e-5), kw.pop("num_epochs", 100),
                                  (float(e_lo), float(e_hi)), kw.pop("decay_sigma", 0.5), kw.pop("device", "cpu"),
                                  str(out_dir), paths["embeddings"], paths.get("graph_output"),
                                  hr_npz_path=paths.get("npz"), **kw)
        pred = out_dir / f"{Path(paths['embeddings']).stem}_pred.hdf5"
        if pred.is_file():
            self.h["projected"] = as_hr(str(pred))
        self.results["subspace"] = out
        return out

    # ---- derived materials ----
    def derive_supercell(self, M, open_axes=(), vacuum=15.0, which="raw", region=None, hamiltonian="tile",
                         name=None):
        """Supercell (rows of ``M`` in units of this cell) with optional open boundaries — exact H(R) surgery;
        returns a new Material carrying the tiled Hamiltonian as ``h["raw"]``. ``region`` keeps only the atoms
        inside a region (as in the desktop app; see :func:`tailwater.finite.cut_region`). ``hamiltonian="model"``
        returns the structure only, for a fresh ``compute()``."""
        from . import finite
        at, hr, _info = finite.build(self.atoms, np.asarray(M, int), open_axes=open_axes, vacuum=vacuum,
                                     hr=self.h.get(which))
        if region:
            at, hr, _n = finite.cut_region(at, hr, region)
        m = Material(at, client=self.client, name=name or f"{self.name}_sc")
        if hr is not None and hamiltonian == "tile":
            m.h["raw"] = hr
        return m

    def derive_defects(self, remove=(), shifts=None, anderson=None, which="raw", name=None):
        """Vacancies (``remove`` atom indices), on-site shifts {atom: eV} and Anderson disorder
        ``dict(W=..., seed=..., species=...)`` applied to the Hamiltonian directly (no new API call). All atom indices
        refer to this Material's atoms (shifts and disorder are applied before the vacancies, as in the desktop app)."""
        from . import finite
        at, hr = self.atoms, self.h.get(which)
        if (shifts or anderson) and hr is None:
            raise ValueError("On-site shifts and Anderson disorder edit the Hamiltonian; compute() it first.")
        if shifts:
            hr = finite.shift_onsite(hr, at, shifts)
        if anderson:
            hr, _v = finite.anderson(hr, at, **anderson)
        if remove:
            at, hr = finite.remove_atoms(at, hr, list(remove))
        m = Material(at, client=self.client, name=name or f"{self.name}_defect")
        if hr is not None:
            m.h["raw"] = hr
        return m

    def derive_substitution(self, changes=None, additions=None, name=None):
        """Substitutions {atom: element} / interstitials [(element, frac)]: structure-only; the returned Material
        needs ``compute()`` (a new API call)."""
        from . import finite
        at = self.atoms
        if changes:
            at = finite.substitute(at, changes)
        if additions:
            at = finite.add_atoms(at, additions)
        return Material(at, client=self.client, name=name or f"{self.name}_mod")

    # ---- interatomic potentials (MACE-MH-1 or your own) ----
    def relax(self, model="mh1", head="omat_pbe", file=None, fmax=0.02, steps=300, optimizer="FIRE",
              relax_cell=True, max_step=None, device="cpu", name=None, **kw):
        """Relax with an interatomic potential, as the desktop app does: ``model`` "mh1" (MACE-MH-1, ``head``),
        "mace_file" (your ``.model`` file) or "python" (a file defining ``get_calculator(device)``). Returns a new
        Material at the relaxed geometry (no Hamiltonian yet); the run info is in ``.results["relax"]``."""
        from . import mlip
        at, info = mlip.relax(self.atoms, _mlip_calculator(model, head, file, device),
                              mode="cell" if relax_cell else "atoms", fmax=fmax, steps=steps, optimizer=optimizer,
                              max_step=max_step, **kw)
        m = Material(at, client=self.client, name=name or f"{self.name}_relaxed")
        m.results["relax"] = info
        return m

    def phonons(self, supercell=None, disp=0.01, model="mh1", head="omat_pbe", file=None, device="cpu", **kw):
        """Phonons with an interatomic potential (:func:`tailwater.eph.phonon_grids`), as in the desktop app;
        the result feeds :meth:`eph`."""
        from .eph import phonon_grids
        r = phonon_grids(self.atoms, _mlip_calculator(model, head, file, device), supercell=supercell, disp=disp, **kw)
        self.results["phonons"] = r
        return r

    # ---- many-geometry workflows ----
    def _uncut_source(self):
        """Hamiltonian source for e-ph / dielectric: these need the uncut H (``hop_threshold=-1``)."""
        if self.client is None:
            from .api import Client
            return Client(hop_threshold=-1)
        if getattr(self.client, "hop_threshold", None) != -1:
            import warnings
            warnings.warn("This calculation needs the uncut Hamiltonian; your Client has hop_threshold="
                          f"{getattr(self.client, 'hop_threshold', None)!r}. Use Client(hop_threshold=-1).")
        return self.client

    def dielectric(self, phonons=None, **kw):
        """Static dielectric constant (:func:`tailwater.dielectric.static`). The desktop app's names work too:
        ``eps_inf`` (= ``compute_eps_inf``), ``eps_inf_value`` (= ``eps_inf_override``), ``soft_modes`` (= ``soft``),
        ``soft_threshold_cm`` (= ``threshold_cm``). ``hamiltonian=`` overrides the H source."""
        from .dielectric import static
        _alias(kw, eps_inf="compute_eps_inf", eps_inf_value="eps_inf_override", soft_modes="soft",
               soft_threshold_cm="threshold_cm")
        st = phonons.structure() if phonons is not None else self.structure
        src = kw.pop("hamiltonian", None) or self._uncut_source()
        return self._save("dielectric", static(st, src, phonons=phonons, **kw))

    def born_charges(self, **kw):
        from .dielectric import born_charges
        src = kw.pop("hamiltonian", None) or self._uncut_source()
        return self._save("born", born_charges(self.structure, src, **kw))

    def eph(self, phonons=None, **kw):
        """Finite-difference e-ph coupling, lambda, Tc and rho(T) (:func:`tailwater.eph.run`). The desktop app's
        names work too: ``fd_step`` (= ``h``), ``api_parallel`` (= ``max_workers``), ``T_min``/``T_max``/``T_step``
        (= ``T_range``). ``hamiltonian=`` overrides the H source; ``out_dir`` defaults to ``workdir/eph_fd`` so
        ``result.rho(...)`` works afterwards."""
        from .eph import run
        _alias(kw, fd_step="h", api_parallel="max_workers")
        t = (kw.pop("T_min", None), kw.pop("T_max", None), kw.pop("T_step", None))
        if any(v is not None for v in t):
            kw.setdefault("T_range", (0.0 if t[0] is None else t[0], 500.0 if t[1] is None else t[1],
                                      10.0 if t[2] is None else t[2]))
        if phonons is None:
            phonons = self.results.get("phonons")
        if self.workdir is not None:
            kw.setdefault("out_dir", str(self.workdir / "eph_fd"))
        src = kw.pop("hamiltonian", None) or self._uncut_source()
        return self._save("eph_fd", run(self.structure, src, phonons, **kw))


def _alias(kw, **names):
    """Accept the desktop app's argument names: move ``kw[app_name]`` to ``kw[package_name]``."""
    for app, pkg in names.items():
        if app in kw:
            v = kw.pop(app)
            if pkg in kw:
                raise TypeError(f"give either {app!r} or {pkg!r}, not both")
            kw[pkg] = v


def _range(kw, key):
    """``emin``/``emax`` -> ``kw[key] = (emin, emax)``."""
    if "emin" in kw or "emax" in kw:
        lo, hi = kw.pop("emin", None), kw.pop("emax", None)
        if lo is not None and hi is not None:
            kw.setdefault(key, (float(lo), float(hi)))
        elif lo is not None or hi is not None:
            raise TypeError("give both emin and emax")


def _mlip_calculator(model, head, file, device):
    from . import mlip
    if model == "mh1":
        return mlip.mh1_calculator(head or "omat_pbe", device=device)
    if model == "mace_file":
        if not file:
            raise ValueError("model='mace_file' needs file= (a MACE .model file)")
        return mlip.mace_calculator(file, head=head, device=device)
    if model == "python":
        if not file:
            raise ValueError("model='python' needs file= (a .py file defining get_calculator(device))")
        return mlip.calculator_from_file(file, device=device)
    raise ValueError(f"model must be 'mh1', 'mace_file' or 'python'; got {model!r}")
