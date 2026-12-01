"""Tailwater — client and post-processing toolkit for the Tailwater Wannier-Hamiltonian inference API.

Hamiltonians H(R) come from the hosted API; everything else runs locally on them:

    import tailwater as tw
    client = tw.Client()                                  # credentials from env / ~/.config/tailwater
    mat = tw.Material.from_file("TiO2.cif", client=client, workdir="runs/TiO2")
    mat.compute()                                         # one API call -> mat.hr (SparseHR)
    mat.bands(project="element").plot()

The same calculations are plain functions on (hr, structure): ``tw.band_structure``, ``tw.dos``,
``tw.fermi_surface``, ``tw.effective_masses``, ``tw.finite.supercell``, ``tw.transport.run_wannierberri``,
``tw.negf.Device``, ``tw.phonons.compute``, ``tw.dielectric.static``, ``tw.eph.run``, ``tw.hubbard.run`` (``V=`` for U + V),
``tw.long_range``, ``tw.cohp``, ``tw.subspace_projection``, ``tw.finetune_heads_multi`` ... See
``docs/`` and ``examples/`` (one per desktop-app tab).

Conventions (k-points, orbital positions, spin, energy zero, units) are documented in
:mod:`tailwater.conventions`.

Imports are lazy: ``import tailwater`` loads no torch / e3nn; a name is imported from its submodule the first time
it is used. Heavy optional pieces raise an ImportError naming the extra to install.
"""
import importlib as _importlib

__version__ = "0.14.2"

# name -> submodule (relative). Every name here is importable as `from tailwater import name`.
_EXPORTS = {
    # client
    "tw_api_call": "client",
    "tb_model": "client",
    "remaining_credits": "client",
    "k_cart_from_frac": "client",
    # wb_helpers
    "wb_system_with_spin": "wb_helpers",
    "spin_pairs_from_basis_json": "wb_helpers",
    "spin_pairs_from_model_topology": "wb_helpers",
    "build_ss_r0": "wb_helpers",
    # heads_only_model
    "HeadsOnly": "heads_only_model",
    "CovariantOnsiteHead": "heads_only_model",
    "CovariantEdgeHead": "heads_only_model",
    "load_heads_only_checkpoint": "heads_only_model",
    "save_heads_only_checkpoint": "heads_only_model",
    # heads_only_v4
    "HeadsOnlyV4": "heads_only_v4",
    # finetune_heads
    "data_family_of": "finetune_heads",
    "default_heads_checkpoint_for": "finetune_heads",
    "subspace_projection": "finetune_heads",
    # multi_finetune
    "prepare_finetune_target": "multi_finetune",
    "prepare_finetune_targets_from_directory": "multi_finetune",
    "prepare_finetune_targets_from_directory_vbm": "multi_finetune",
    "align_target_to_vbm": "multi_finetune",
    "finetune_heads_multi": "multi_finetune",
    "build_active_mask": "multi_finetune",
    "build_edge_targets_from_hr": "multi_finetune",
    "active_orbitals_from_win": "multi_finetune",
    "infer_active_orbitals_from_hr": "multi_finetune",
    "parse_win_projections": "multi_finetune",
    "parse_win_site_projections": "multi_finetune",
    "parse_win_atoms": "multi_finetune",
    "parse_win_lattice": "multi_finetune",
    "parse_win_fermi_energy": "multi_finetune",
    "structure_from_win": "multi_finetune",
    "SPATIAL_LABEL_TO_INDEX": "multi_finetune",
    # subspace_utils
    "resolve_R_table": "subspace_utils",
    "Subspace_H_MSE_Loss": "subspace_utils",
    "Subspace_H_MAE_Loss": "subspace_utils",
    "Subspace_EigLoss": "subspace_utils",
    "Eigenvalue_Only_Loss": "subspace_utils",
    "make_eigenvalue_only_data": "subspace_utils",
    "build_subspace_active_mask": "subspace_utils",
    "write_subspace_basis_file": "subspace_utils",
    "SPATIAL_BASIS_LABELS": "subspace_utils",
    "SPIN_BASIS_LABELS": "subspace_utils",
    # hr_export
    "build_hr_model": "hr_export",
    "build_hr_model_fast": "hr_export",
    "write_hr_output": "hr_export",
    # sparse
    "SparseHR": "sparse",
    # fermi
    "zval_table_from_pseudo": "fermi",
    "count_valence_electrons": "fermi",
    "fermi_from_Hk": "fermi",
    "FermiResult": "fermi",
    "occupied_from_target": "fermi",
    "Occupancy": "fermi",
    # ldos
    "local_dos": "ldos",
    "ldos_map": "ldos",
    "ldos_volume": "ldos",
    "ldos_sweep": "ldos",
    "orbital_weights": "ldos",
    "LDOSVolumeResult": "ldos",
    "orbital_groups": "ldos",
    "OrbitalGroups": "ldos",
    "LocalDOSResult": "ldos",
    "LDOSMapResult": "ldos",
    # orbitals
    "restrict_orbitals": "orbitals",
    "projections_from_win": "orbitals",
    "active_projections_from_win": "orbitals",
    "set_head_projections": "orbitals",
    "get_head_projections": "orbitals",
    "default_projections_for_element": "orbitals",
    "model_projections": "orbitals",
    # convert
    "to_pb": "convert",
    "to_pythtb": "convert",
    "to_kwant": "convert",
    "to_hr_dat": "convert",
    "to_hdf5": "convert",
    "as_tbmodels": "convert",
    # wannier_wizard
    "BulkDOS": "wannier_wizard",
    "SurfaceSpectralDensity": "wannier_wizard",
    "SurfaceGreensFunction": "wannier_wizard",
    "FermiArcMap": "wannier_wizard",
    "BandStructure": "wannier_wizard",
    "BulkDOSResult": "wannier_wizard",
    "SurfaceSpectralDensityResult": "wannier_wizard",
    "SurfaceGreensFunctionResult": "wannier_wizard",
    "FermiArcMapResult": "wannier_wizard",
    "BandStructureResult": "wannier_wizard",
    "tetrahedron_dos": "wannier_wizard",
    "broaden": "wannier_wizard",
    "generate_k_path": "wannier_wizard",
    "bulk_band_structure": "wannier_wizard",
    "compute_band_edges": "wannier_wizard",
    "align_to_vbm": "wannier_wizard",
    # lineup
    "ZeroFieldLineup": "lineup",
    "LineupResult": "lineup",
    "zero_field_lineup": "lineup",
    "lineup_ensemble": "lineup",
    # long_range
    "long_range": "long_range",
    "LongRangeResult": "long_range",
    "classify_geometry": "long_range",
    # polar
    "planar_field": "polar",
    "planar_regions": "polar",
    "bulk_polarization": "polar",
    "PolarResult": "polar",
    # cohp
    "cohp": "cohp",
    "CohpResult": "cohp",
    "Bond": "cohp",
    # surface_charge
    "surface_charge_density": "surface_charge",
    "load_hr": "surface_charge",
    "supercell_self_check": "surface_charge",
    # constants
    "NeighBrs": "constants",
    "NUM_ELEMENTS": "constants",
    # ---- 0.14: GUI capabilities (see PACKAGE_EXPANSION_PLAN.md) ----
    # api
    "Client": "api",
    "HamiltonianSource": "api",
    "structure_key": "api",
    # hr
    "as_hr": "hr",
    "eig": "hr",
    "eig_weights": "hr",
    "basis_of": "hr",
    "default_electrons": "hr",
    # conventions
    "recip": "conventions",
    "kmesh": "conventions",
    "wrap_positions": "conventions",
    # structure
    "assess_long_range": "structure",
    "kpath": "structure",
    "surface_frame": "structure",
    # bands
    "band_structure": "bands",
    "BandsResult": "bands",
    "dos": "bands",
    "DOSResult": "bands",
    "plot_bands": "bands",
    # masses
    "effective_masses": "masses",
    "band_extrema": "masses",
    "MassesResult": "masses",
    # fermi_surface
    "fermi_surface": "fermi_surface",
    "FermiSurfaceResult": "fermi_surface",
    # transport
    "run_wannierberri": "transport",
    "to_wannierberri": "transport",
    "kpm_conductivity": "transport",
    "TransportResult": "transport",
    "WB_CALCULATORS": "transport",
    # negf
    "Device": "negf",
    # phonons
    "GammaPhonons": "phonons",
    "gamma_phonons": "phonons",
    # dielectric
    "born_charges": "dielectric",
    "BornResult": "dielectric",
    "DielectricResult": "dielectric",
    # eph
    "EphResult": "eph",
    # hubbard
    "HubbardResult": "hubbard",
    "HubbardUVResult": "hubbard_uv",
    # long_range_auto
    "AutoLongRangeResult": "long_range_auto",
    # results
    "save_result": "results",
    "load_result": "results",
    # material
    "Material": "material",
    # models
    "ModelInfo": "models",
    "MODELS": "models",
    "DEFAULT_MODEL": "models",
    "list_models": "models",
    "get_model": "models",
}

# Submodules that are also part of the public surface (``tw.finite.supercell(...)`` etc.).
_SUBMODULES = {
    "conventions", "hr", "structure", "finite", "bands", "masses", "fermi_surface", "transport", "negf",
    "phonons", "dielectric", "eph", "hubbard", "hubbard_uv", "dft", "results", "api", "material", "mlip", "kpm_transport",
    "sparse", "client", "convert", "orbitals", "fermi", "ldos", "lineup", "polar", "neutrality",
    "surface_charge", "wannier_wizard", "wb_helpers", "subspace_utils", "multi_finetune", "finetune_heads",
    "hr_export", "heads_only_model", "heads_only_v4", "constants", "long_range_auto", "negf_current", "eph_fd", "models",
}

# Function names that shadow their own submodule (``tailwater.long_range`` is the FUNCTION). Resolve them eagerly
# so a later ``from tailwater.long_range import X`` cannot replace the function attribute with the module.
_SHADOWING = ("long_range", "cohp", "fermi_surface")


def __getattr__(name):
    mod = _EXPORTS.get(name)
    if mod is not None:
        value = getattr(_importlib.import_module("." + mod, __name__), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        value = _importlib.import_module("." + name, __name__)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'tailwater' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS) | _SUBMODULES)


for _n in _SHADOWING:
    globals()[_n] = getattr(_importlib.import_module("." + _EXPORTS[_n], __name__), _n)
del _n

__all__ = ["__version__", *_EXPORTS]
