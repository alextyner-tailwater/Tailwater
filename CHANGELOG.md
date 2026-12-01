# Changelog

All notable changes to the `tailwater` package. This project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.14.2] - 2026-12-01

### Added

- **Custom surface k-paths.** ``Material.surface(..., path=[("X", (0.5, 0)), ("Γ", (0, 0)), ("M", (0.5, 0.5))])``
  replaces the automatic surface path, like the desktop app's custom path: fractional (k1, k2) in the surface cell's
  reciprocal basis, for ``method="gf"`` and ``"kpm"``. Points may also be ``{"label", "k"}`` dictionaries (as
  ``surface_frame`` returns them) or unlabelled pairs; ``k_path=`` / ``k_labels=`` work too (before, they raised a
  duplicate-argument error).
- **The desktop app's options from Python.** ``Material`` methods accept the app's argument names and settings:
  ``dos`` (``kmesh``, ``engine``, ``kpm_nc``, ``kpm_nv``; ``vacuum_axes`` can now be given), ``ldos`` (``emin``/``emax``,
  ``kmesh``, ``engine``, ``kpm_nc``, ``kpm_nv``), ``cohp`` (``emin``/``emax``), ``bands`` (``nodes``,
  ``density_scale`` = the app's density setting, and the app's ``{"by": ..., "atoms": [...]}`` projection),
  ``surface`` (``emin``/``emax``/``n_energies``, default -2..2 eV in 201 steps; ``layers``, ``moments``, ``probes``,
  ``iterations``, ``eta``, ``n_path``; ``nk`` for Fermi-arc maps), ``transport`` ("kpm_cond" / "kpm_optcond",
  ``kpm_nc``/``kpm_nv``, ``emin``/``emax``/``n_e``, ``wmin``/``wmax``/``n_w``, a k-mesh list for KPM), ``hubbard``
  (``u_eff``, ``nelectrons``, ``v_pairs``, ``restart=True``; slab vacuum axes found automatically), ``eph``
  (``fd_step``, ``api_parallel``, ``T_min``/``T_max``/``T_step``) and ``dielectric`` (``eps_inf``, ``eps_inf_value``,
  ``soft_modes``, ``soft_threshold_cm``).
- **``Material.relax()`` and ``Material.phonons()``** with MACE-MH-1 (``head``), your own MACE file or a Python
  calculator, as in the app (defaults: ``omat_pbe`` head, FIRE).
- **Derived materials:** ``derive_supercell(region=..., hamiltonian="model", name=...)``; ``name=`` on
  ``derive_defects`` and ``derive_substitution``.
- ``hubbard.run(initial=...)`` restarts the variational and U + V solvers.
- **Held-out test of a fine-tuned head:** ``tailwater.dft.test_head(test_dir, head, client, e_lo, e_hi,
  target="wannier" | "eigenvalues")``, the desktop app's *Test on held-out set*. It compares bands with each
  material's reference Wannier Hamiltonian, or eigenvalues with DFT runs, inside the energy window, optionally also
  without the head, and returns a ``HeldOutResult`` with the MAE per material and for the set, ``summary()`` and
  ``plot()``.

### Changed

- ``Material.subspace`` now stores the projected Hamiltonian as ``h["projected"]`` (as documented) and uses the app's
  defaults (100 epochs, ``decay_sigma`` 0.5 eV).
- ``Material.derive_defects`` applies on-site shifts and disorder before removing atoms, so every index refers to the
  original atoms (as in the app); shifts without a Hamiltonian now raise instead of being dropped.
- ``Material.eph``, ``dielectric`` and ``born_charges`` take ``hamiltonian=`` (before, it raised a duplicate-argument
  error), default to an uncut-Hamiltonian client when none is set, and ``eph`` writes to ``workdir/eph_fd`` so
  ``result.rho(...)`` works. ``Material.long_range`` warns when the Hamiltonian has no long-range latents.
- ``Material.compute(workdir=...)`` and ``Material.negf_device(structure=...)`` no longer raise duplicate-argument
  errors.

## [0.14.1] - 2026-12-01

### Fixed

- **KPM surface spectra took only the first two energies.** ``Material.surface(..., method="kpm")`` and
  ``SurfaceSpectralDensity`` read ``energies`` as ``(emin, emax)``, so a grid such as ``np.linspace(-2, 2, 101)`` was
  cut to its first two points (-2 to -1.96 eV). Both forms now work: ``(emin, emax)`` as before, or a grid like the
  ``"gf"`` method takes, in which case the spectrum is returned on exactly that grid.

## [0.14.0] - 2026-11-30

### Highlights

- **The current Tailwater model by default.** Hamiltonians come from the current model, shown as "Tailwater"; the
  previous model stays available with ``Client(model="V4.0")``. Every Hamiltonian includes a built-in band-alignment
  correction for interfaces.
- **Everything in the desktop app, from Python.** New ``Client`` and ``Material`` classes, and modules for supercells
  and defects, transport and optics, quantum transport (NEGF), phonons, dielectric response, electron–phonon coupling,
  Hubbard U and U + V, DFT inputs and fine-tuning, and the long-range report.
- **DFT inputs in the model's basis.** ``tailwater.dft`` writes Wannier90 projections with the extra s′ and p′ shells
  the model uses, and fine-tuning reads them back.
- **Fixes.** Fine-tuning on materials with extra shells (Mo, Cu), the Hubbard solver, the kwant and QuaTrEx transport
  engines, and display names for models.
- **A new manual** at https://tailwater.readthedocs.io, with a references page listing what to cite.

The detailed notes follow. 0.13.0 was never uploaded to PyPI; this release follows 0.12.0 there and includes
everything listed under 0.13.0 below, except that release's note about the served default (the server default for
requests that name no model is V4.0).

### Release preparation (2026-11-30)

Every public capability was run end to end against the current model through the deployable API code (in-process),
and the Hamiltonians compared with the desktop app's local model service (max eigenvalue difference <= 3e-6 eV,
including a 32-atom GaAs | AlAs stack with the built-in long-range shift).

- **Naming.** The current model is shown as **"Tailwater"** (``get_model("tailwater")``, alias ``"latest"``); its
  API identifier stays ``SANJUAN`` (what ``?model=`` sends), so servers and older apps are unaffected. Report texts,
  docstrings and messages say "built-in long-range shift" instead of the internal stage names. The packaged head of
  the current model is now ``HeadsOnly_Tailwater.pth``. Keyword and file-format names (``stage1=``, ``U_s1``,
  ``stage1_applied``, ``tailwater.stage1_layer``) are unchanged for compatibility.
- ``tw_api_call(model=...)`` resolves display names and aliases (``model="Tailwater"`` used to be sent verbatim and
  rejected by the server); ``Client`` shows the display name.

### Fixes from the desktop-app sweep (2026-11-30)

- ``negf.sigma_kwant`` (the kwant engine): kwant's mode solver is unstable when the layer coupling has near-zero
  singular values (Si, 32 orbitals per layer: down to 4e-7 eV at some k). It raised "Numbers of left- and
  right-propagating modes differ" or returned a wrong self-energy without an error. Channels below 1e-5 of the
  largest are now dropped (an H change of ~1e-5 eV); T stays integer to ~3e-6 on Si and Cu.
- ``finetune_heads_multi(loss_mode="eig_only")`` crashed on Wannier (H(R)) targets ("Eigenvalue_Only_Loss requires
  gdata.kpts ..."). For a target without stored DFT eigenvalues it now uses the eigenvalue loss against the target
  H's own bands (the subspace eigenvalue loss without the H-MAE term).
- ``hubbard_uv.run``: default ``maxiter`` 240 -> 500. U + V on NiO (mesh 2) needs ~290 L-BFGS evaluations; with
  fewer it reported "not converged" and returned no corrected Hamiltonian.

### QuaTrEx NEGF engine (2026-11-30)

- ``negf.scan(..., engine="quatrex")`` / ``Device.transmission(engine="quatrex")``: leads with fewer than 256
  orbitals per layer now use qttools' exact NEVP (``Full``) instead of the Beyn contour, whose eigenvalue budget can
  miss modes on small or unusual leads and return a wrong self-energy without an error (a 64-orbital test lead gave
  T = 0 where kwant gives 32). ``QuatrexOBC(nevp="auto"|"beyn"|"full")``; an explicit ``m_0`` keeps Beyn. Cu(001)
  (104 orbitals per layer): QuaTrEx = kwant to 4e-14, and about twice as fast as Beyn.

### DFT -> Wannier inputs in the model's basis (2026-11-30)

- **New ``tailwater.model_projections(structure)``**: per-site shells of the basis the current model builds its H(R)
  in: s/p/d, plus s' + p' on Cu-type elements and s' on Mo-type elements (Mo, Nb, W, Ti, Fe, ...) whose nearest
  neighbours are all metals (their plain s is the semicore s, s' the valence s). Matches the server's graph flags on
  141 test structures.
- **``dft.write_wannier_inputs`` / ``wannier_recipe`` now write those shells** (``basis="model"``, the default;
  ``basis="standard"`` keeps s/p/d only). The s'/p' go on a second projection line for the same site with a one-node
  radial function, ``f=x,y,z:l=0:r=2`` (``l=0;l=1:r=2`` for s' + p'), right after its s/p/d line, so each atom's
  Wannier functions stay together in the model's order. bcc Mo: num_wann 36 -> 40. Each material's basis is listed
  in the result and the README.
- **The fine-tune reads these .win files.** New ``parse_win_site_projections``; ``active_orbitals_from_win`` and
  ``parse_win_projections`` accept per-site ``f=``/``c=`` lines, ``l=`` / ``l=1,mr=1`` syntax, ``r=2`` (s'/p'),
  a repeated s/p on one atom (its s'/p'), ``begin projections`` as well as ``begin_projections``, comments, and
  ``atoms_frac``. Previously the .win files ``tailwater.dft`` wrote could not be parsed at all and the orbitals were
  guessed from the hr-file.

### Fixed (2026-11-30)

- **Fine-tuning targets with extra shells** (s' only, e.g. Mo: 20 orbitals per atom; s' + p', e.g. Cu: 26):
  ``prepare_finetune_target`` fell back to a per-atom count table when the API's ``.win`` did not list the extra
  shells, and raised "Atom block of size 20/26 cannot be mapped". The orbitals now come from the embedding graph's own
  flags (the server's layout) whenever every atom's count matches them (new ``active_orbitals_from_graph``); the
  count table, now matched to the graph's basis width, remains the fallback for restricted DFT projections.
- **``hubbard.run`` returned no corrected Hamiltonian when the mixing SCF stalled** (e.g. NiO, U = 6 eV: residual
  0.03-0.3 eV after 200-400 steps). New ``solver="auto"`` (default) switches to the variational solver of
  ``tailwater.hubbard_uv`` (same functional, the desktop app's default) when mixing does not converge; ``"mixing"``
  keeps the old behaviour, ``"variational"`` skips mixing. NiO now converges (gap 2.26 eV, local moments +-1.5 muB).
- ``tailwater.finite`` functions accept a pymatgen ``Structure`` (or a file path) as well as ASE ``Atoms``.
- ``GammaPhonons.summary()`` crashed for one-atom cells (no optical modes).
- Stale example comments (uncut H and per-atom long-range values are served now).

### Static Hubbard U + V (2026-11-25)

- **`tailwater.hubbard_uv`**: fixed-H0 extended Dudarev U + V (Timrov et al. 2023): U on full d shells, V on every
  undirected bond of the chosen element pairs within a cutoff (d shell of a d-shell element, else its p shell),
  per-site U and per-bond V, analytic-gradient L-BFGS on the auxiliary-potential free energy, optional ferromagnetic
  seed (time reversal dropped). Returns the corrected SparseHR with the on-site potentials and the inter-site hoppings
  T_b = -V n_b. `hubbard.run(..., V=[{"pair": "Mn-O", "V": 2.5, "cutoff": 2.5}])` hands over to it.
- Ported from `GM/hubbard_postprocessing/uv_model.py`; `tests/test_hubbard_uv.py` checks the gradient, phases, bond
  counting, the corrected H(k), agreement with the U-only solver and with the original code to 1e-12, and that the
  lambda-MnO2 point (U 4.762, V 2.5 eV) fitted to the PBEsol+U+V gap (2.0517 eV) replays to 2.0509 eV.

### Fine-tuning with the built-in long-range shift in the loop (2026-11-24)

- **`tailwater.stage1_layer`**: The current model's built-in long-range shift is a fixed layer after the heads. `HeadsOnlyV4`
  adds `gdata.stage1_U` (one constant per atom on all its orbitals) right after the s′ constants, so every fine-tune
  fits H = H_heads + U: the heads learn only what long-range shift does not capture, and the H the API serves for the
  fine-tuned head (heads + the long-range shift, added by the server) is exactly the one that was fitted (checked: 7.6e-6 eV on a
  GaAs | AlAs stack, U ±0.17 eV).
- `subspace_projection(..., stage1="auto")`, `prepare_finetune_target(..., stage1="auto")`, `dft.finetune_on_dft`:
  U comes from the embeddings file (`stage1_latents`) or the bundle's `lr_heads.npz`. A target that contains a
  non-negligible long-range shift without latents is refused (it would be counted twice); `stage1=False` trains the
  heads alone. Checkpoints record `trained_with_stage1`.
- `fetch_embeddings_with_stage1`: embeddings for fine-tuning from the project bundle with `return_long_range=true`
  (same cost), with U stored inside the .pt. Used by `prepare_finetune_targets_from_directory(generate_embedding=True)`
  and `dft.finetune_on_dft`; `Material.subspace` requests the latents too.

### Long-range best practices (2026-11-23)

- The oxygen-density step is now reported as "Interface dipole (oxygen density)"; it still fires only at SiO2 | oxide
  contacts, where it is calibrated, and its reason names the pair (e.g. "SiO2 | Y oxide (Y32O42)").
- The learned electrostatics head row is left out of the `long_range_auto` report unless `electrostatics="on"`.
- **`tailwater.lr_rules`**: `segment_layers`, `recommend`,
  `oxygen_density_dipole` (Kita–Toriumi dipole at SiO2 | oxide contacts), plus the long-range shift `smoother` (Gaussian
  neighbour average, σ 2.5 Å, taper 7.5 Å) and `stage1_shift` (U = −Sφ, zero kept on the metal layers, else the
  atom mean; a no-op in one material).
- **`long_range_auto.auto`** applies the steps alignment → oxygen-density dipole → polar fields → learned
  electrostatics. The long-range shift already built into the Hamiltonian is reported, not re-applied
  (`alignment="off"` removes it); learned electrostatics is off unless `electrostatics="on"`. Polar bound
  charges are detected on the raw model H. The report carries the layers found and notes (metal contact,
  oxide | oxide ±1.5 eV caveat).

### Added
- **Model registry (`tailwater.models`)**: `list_models()`, `get_model()`, `DEFAULT_MODEL`. **Tailwater**
  (the current model, identifier `SANJUAN`) is the default;
  **V4.0**, the previous model, stays available (`Client(model="V4.0")`, the app's Model tab). `Client(model=...)`
  accepts display names and aliases; new releases are added to the registry.
- **This package always sends `?model=`** (`tw_api_call(model=None)` now means `DEFAULT_MODEL`, the current model). The
  server's default for requests without it stays V4.0 on purpose, so tailwater 0.13 and older, the beta desktop
  app and raw HTTP callers see no change.
- **`tailwater.Client`** (`api.py`): credentials from `TAILWATER_USER`/`TAILWATER_PASSWORD` or
  `~/.config/tailwater/credentials.json` (mode 600, `Client.save_credentials`); a content-addressed cache (re-running
  a script spends no credits); `compute_many` (concurrent, retries 5xx with backoff, never retries 401/402);
  `cost()` / `dry_run` API-call estimates; `hop_threshold` (-1 = uncut H) and `return_long_range` forwarded as query
  parameters (ignored by servers that predate them). Structures are canonicalised before upload (coordinates in
  [0, 1), round-off snapped to the face). `tw_api_call(..., extra_params=)` underneath.
- **`tailwater.Material`**: a structure plus named Hamiltonians (raw / long_range / hubbard / finetuned) and every
  analysis as a method, mirroring a material tab of the app.
- **Shared core**: `tailwater.hr` (`as_hr` resolver for .npz / .hdf5 / _hr.dat / tbmodels, batched H(k) and
  memory-bounded `eig` on CPU or torch, orbital basis and groups), `tailwater.conventions` (units, frames,
  `wrap_positions`), `SparseHR.basis` / `.meta` / `.copy()` / `.eig()` (saved without pickle).
- **`tailwater.structure`**: canonical form, vacuum axes, geometry class, long-range assessment, k-paths in the
  input cell's frame (slab-aware), path sampling, surface frames for conventional (hkl).
- **Band structure / DOS**: `band_structure` with fat bands (element / shell / atom / custom groups), automatic
  shift-invert above 3000 orbitals, multi-model overlays, DFT overlay; `dos` with projected DOS (tetrahedron, sums
  to the total).
- **`effective_masses`** / **`band_extrema`** (directional masses, mass tensor, Kramers handling) and
  **`fermi_surface`** (3D meshes / 2D contours in the first BZ, velocity colouring, BXSF export).
- **`tailwater.finite`**: exact supercells of H(R), open boundaries, region cuts, vacancies, on-site shifts,
  Anderson disorder; substitutions / interstitials as structure edits.
- **`tailwater.transport`**: `to_wannierberri` (correct centres + spin operator), the app's 13 calculator presets
  with SI scaling (`WB_CALCULATORS`), `run_wannierberri`, `suggest_grid`, and in-process **KPM** DC / optical
  conductivity for large cells. Works with WannierBerri 0.15 and 26.x.
- **`tailwater.negf.Device`**: two-terminal ballistic NEGF (kwant or QuaTrEx self-energies) with gate, bias drop,
  Anderson disorder, Landauer current and kwant current maps.
- **`tailwater.phonons`** (any ASE calculator + phonopy; phonopy imports; dispersion, DOS) and single-mode **SCPH**
  for soft polar modes; **`tailwater.mlip`** (MACE / MACE-MH-1 helpers, relaxation that never strains vacuum).
- **`tailwater.dielectric`**: eps_inf (Kubo), Born charges (Berry phase, symmetry-reduced, 1/delta extrapolated,
  ASR sign; displaced Hamiltonians re-homed so backend wrapping cannot corrupt them), eps_ionic, `static()`.
  Reproduces the app's rutile / corundum runs.
- **`tailwater.eph`**: finite-difference electron-phonon (alpha2F, lambda, omega_log, Allen-Dynes Tc, rho(T)) with
  a guard against cut Hamiltonians.
- **`tailwater.hubbard`**: static Dudarev U on d shells (fixed-H0 mean field), corrected H(R).
- **`tailwater.dft`**: DFT -> Wannier and eigenvalue-run inputs (QE / VASP), eigenvalue readers, eigenvalue
  fine-tuning targets and `finetune_on_dft`.
- **`tailwater.long_range_auto`**: the app's Auto long-range rules and report; trained-heads path when per-atom
  latents are available (`Client(return_long_range=True)`), physics path otherwise.
- **`tailwater.results`**: results saved in the app's envelope (`save_result` / `load_result`).
- Examples 20-29 (one per app tab); tests for every new module (toy models with analytic answers, mocked HTTP,
  replay of the app's dielectric runs behind `TAILWATER_SLOW=1`).

### Changed
- `import tailwater` is lazy: 0.15 s, no torch / e3nn until a torch feature is used. Every existing name is still
  importable from the top level.
- Extras: `[wb]`, `[phonons]`, `[negf]`, `[mace]`, `[all]`. torch stays a core dependency in 0.14.

### Fixed
- **`SparseHR.to_tbmodels` and both `hr_export` builders wrapped orbital centres into the cell without moving
  their hops** (tbmodels shifts hops only for hoppings given to its constructor, not `add_hop`). Orbitals stored a
  hair below a cell face (an atom at -2e-8) landed on the far face: the position-gauge H(k) was off by up to 4.3 eV
  (rutile), corrupting Berry curvature, AHC/SHC, optical and shift currents. This is the path `tw_api_call` uses to
  write HDF5 files for systems under 30 atoms. Bands were never affected.
- `make_inputs` (DFT eigenvalue inputs) had `kgrid, density, ecutwfc, ecutrho, encut` commented out of its
  signature by a stray comment.

## [0.13.0] - 2026-10-31

### Changed — V4.1 is the served default

- The API's default model becomes **V4.1**, a V4 fine-tune without per-chunk normalisation, trained with the
  bond-orientation average `H_ij(R) = 1/2 [f(i->j, r) + f(j->i, -r)^dagger]`. Same 26-slot basis and same
  conventions as V4.0. `model="V4.0"` keeps serving the previous model.
- New packaged head `HeadsOnly_V41.pth`. `HeadsOnly_V4.pth` stays and still belongs to V4.0:
  `default_heads_checkpoint_for` picks by the embeddings, and `data_family_of` reports `"V4.1"` for them.
- V4.1 embeddings carry `edge_feat_rev` next to `edge_feat`, and `HeadsOnlyV4` averages both orientations exactly
  as the server does. embeddings.pt is about twice as large for V4.1.

### Upgrade notes

- **Clients before 0.13 cannot fine-tune on V4.1.** The server answers their embeddings and project calls with a
  400 naming this release, because they would apply the wrong head to one bond orientation. Their plain H(R) calls
  are unaffected and move to V4.1.
- **A head fine-tuned on V4.0 is rejected on V4.1** with a 400. Pass `model="V4.0"` to keep using it, or re-run
  the fine-tune on V4.1 embeddings. Fine-tuned heads are stamped `backbone_family="V4.1"`.

### Added — COHP / COOP chemical-bonding analysis (`tailwater.cohp`)

- New `cohp(hamiltonian, structure=None, ...)` -> `CohpResult`: crystal-orbital Hamilton population (COHP),
  Wannier bond index (COOP-like), and projected DOS computed directly from a predicted `H(R)`. The Wannier
  analogue of the WOHP/WOBI descriptors (cf. the `pengwann` package), but evaluated with the **full complex**
  Hamiltonian, `COHP(E) = sum Re[H_mn . D_mn(E)]`, rather than `Re(H)·Re(D)`. Keeping `Im(H)` matters for
  Tailwater's spin-orbit (spinor) basis, whose off-diagonal gauge can be strongly complex (material dependent,
  not physical SOC strength); dropping it under-counts a bond by up to ~2x (e.g. diamond Si). For a real-gauge
  Hamiltonian the result reduces to, and was validated to machine precision against, pengwann.
- Geometry (atoms, orbital->atom map, nearest-neighbour bonds) is recovered from the Hamiltonian's own
  `cell`/`positions`; `structure=` is used only for element labels. Conventions: `E_F = 0`, `nspin = 1`
  (explicit spin-orbital basis). `ICOHP` is Dronskowski-signed (bonding < 0), comparable to LOBSTER.
  `method="real"` reproduces the pengwann behaviour for comparison. See `examples/11_cohp_bonding.py`.
- Validated trends: diamond-C ICOHP ~-8 eV (LOBSTER-consistent), C >> Si covalency, and the
  Ge > GaAs (and Si > AlP) covalency decrease with ionicity, with correct anion charge transfer.
- **Orbital (s/p/d) resolution.** Projected DOS is resolved per shell (`CohpResult.pdos_orbital`,
  `.pdos_species_orbital`, e.g. `"Ga:d"`), and every bond's COHP is decomposed into shell-pair
  channels (`Bond.cohp_by_shell` / `Bond.icohp_by_shell`, keyed `("p","p")` etc.) that sum back to
  the total (to 1e-15). `CohpResult.plot(orbital=True)` colours the pDOS by shell and overlays the
  dominant shell-pair -COHP curves. The shell map is taken from the `.win` beside the `.npz`, an
  explicit `projections=`/`win=`, or inferred from each element and its orbital count. Correctly
  shows, e.g., GaAs Ga/As d-states as non-bonding semicore (shell ICOHP ~0) while p-p carries the
  bond.
- **WOBI (Wannier bond index).** Each bond carries the energy-resolved `wobi` and its integral
  `bond_order` (a Mayer-like `sum|P_mn|^2`), plus the s/p/d decomposition `wobi_by_shell` /
  `bond_order_by_shell` (sum back to the total). Like COHP it is **full-complex**
  (`Re[conj(P_mn) . D_mn]`), so the complex spinor gauge is handled correctly -- the real-only
  `method="real"` under-counts it by the same ~2x on Si/Ge/GaAs. `plot(quantity="wobi")` plots it.

## [0.12.0] — 2026-09-30

### Packaging

- `ase>=3.22` is now a declared dependency. `tailwater.lineup` (and through it `long_range`) builds its bond and
  contact lists with `ase.neighborlist`; before, a clean `pip install tailwater` could not run them.

### Fixed — NumPy 2 compatibility of the DOS sum rules

`BulkDOS.run()` (every method: tetrahedron, Gaussian, KPM) and `local_dos(..., verbose=True)` report their sum rule
with `np.trapz`, which NumPy 2.0 deprecated and the newest NumPy releases removed: the run warned, or failed with
`AttributeError: module 'numpy' has no attribute 'trapz'` after the DOS was computed. They now integrate with
`tailwater._compat.trapezoid` (`np.trapezoid` on NumPy >= 2, `np.trapz` on 1.x). No other NumPy-2-removed API is
used; `test_no_numpy_apis_removed_in_numpy_2` keeps it that way.

### Fixed — one interface per boundary plane in planar stacks

`long_range` counts every contact between two planar layers as an interface, even a single bond per cell
(`min_interface_bonds=1`), because a thin wurtzite stack in a 1x1 cell is crossed by one bond per interface. Each
bond-connected contact patch used to be an interface of its own. A weakly bonded, rough or incommensurate boundary
breaks into many patches, and each got its own step and cells:

- the 460-atom Si/AlN coincidence cell of the InterMat benchmark had its weakly bonded boundary split into 16
  patches of 1-3 bonds, 17 interfaces in all, and the alignment stopped at its iteration limit (`not_converged`);
- the SiO2|Al2O3 boundary of a Si/SiO2/Al2O3/HfO2/Ru gate stack was two patches at one height.

Si/AlN now has its two interfaces (88 and 21 bonds) and converges; its offset is unchanged (-2.77 eV), because the
patches' steps had averaged out.

`ZeroFieldLineup` gains `stack_axis` (default None, unchanged) and `plane_tol` (3.0 A). With a stacking axis, the
contact patches between the same two domains that lie on one plane along it are one interface; the bond count and
`min_interface_bonds` apply to the whole plane. `long_range` sets `stack_axis` once it has verified planar layers.
Of 44 verification structures (InterMat, the polar benchmark, Au-MoS2, Si|a-TiSi, the Ru gate stacks), only the two
above change; the other 42 get identical interfaces in identical order, so their results are unchanged. Tests
`test_contact_patches_on_one_plane_are_one_interface`, `test_one_interface_per_boundary_plane`.

A superlattice with two inequivalent interfaces (GaN/ZnO along c, heterovalent) keeps both: their steps disagree
(-0.34 and +0.61 eV), the flat-band fit is a compromise, and `loop_closure` is flagged. The earlier stricter count
(two bonds per patch) had missed the single-bond interface, which also mixed interface atoms into the layer
interiors.

### Changed

- `LongRangeResult.summary()` prints the message of every alignment flag (it printed only the flag name) and, when
  the interface steps are not transitive (`loop_closure`), every interface's step and residual.

### Added — long-range corrections in one call (`tailwater.long_range`, `tailwater.polar`)

`long_range(hr, atoms)` inspects a structure and applies the long-range electrostatics a
local Tailwater Hamiltonian leaves out, returning the corrected `SparseHR` with a report:

- geometry: bulk / slab / superlattice (planar) / wire / particle;
- alignment when there are two or more material domains (`ZeroFieldLineup`,
  `steps="neutrality"`);
- polarization fields for planar geometries: bound sheets read from the model's own
  (Loewdin) charges — the period-averaged cumulative charge jumps by the bound charge across
  a boundary, terminations included, no bulk reference — then a bare Poisson equation along the
  stacking normal with the model's electrons responding self-consistently (Pulay mixing with a
  local-DOS Newton preconditioner). Metals are equipotential reservoirs; amorphous-layer dipoles
  below their own scatter and space charge next to a layer whose bands cross E_F are reported,
  not applied, by default.

`bulk_polarization(hr, atoms)` gives the King-Smith-Vanderbilt formal polarization of a bulk cell.

Bound charges default to formal oxidation states of each layer's composition on the actual geometry
(`polar_opts=dict(bound_charge="formal")`; `"model"` uses the model's Loewdin charges). Measured against PBE
on identical geometries, formal charges cut the GaN/AlN field error from ~6x to ~2.2x and turn a wrong-sign
ZnO polytype field into none; the compensated ZnO slab is unchanged (docs: "Measured accuracy").

Checks (V4): ZnO(0001) slab bound charge 0.4835 e/cell = the model's bulk Berry phase to 1e-4
(and the ionic Tasker/Noguera value 0.483); self-consistent compensation moves 0.47-0.48 e/cell
(electronic reconstruction); spontaneous polarization of AlN and ZnO within 0.01 C/m^2 of DFT,
GaN wrong in sign (+0.058 vs -0.035). Non-polar stacks pass through unchanged (the lineup result).

`ZeroFieldLineup` gains `min_interface_bonds` (default 2, unchanged): a layered stack in a 1x1
in-plane cell is crossed by a single bond per interface, and `long_range` sets 1 once it has
verified the domains are planar layers (with `stack_axis`, see 0.12.0 above).

Fixed (found by the polar-field benchmark, `benchmarks/polar_fields`): a thin crystalline layer (e.g. 4 GaN
double layers, 10.5 A) showed too few planes inside its interior window for `plane_period`, was treated as
amorphous, and its bound charge was dropped as "below noise" (GaN4/AlN12: sigma 0.29 +- 2.5 C/m^2, no field).
The period now falls back to the structural period of the whole layer (plane spacings and compositions,
`plane_period(..., qabs=)`), and a layer thinner than its interior window + one period is averaged over one
period centred in it. Layers that already had a period, and amorphous layers, are unchanged.

Fixed (found on the Au(111)-MoS2 contact of Khakbaz et al. 2021):
- `ZeroFieldLineup` fixed every metal at 0 on the assumption that the model's zero is the metal's Fermi level. That is
  the bulk training convention, but V4 puts the Fermi level of a six-layer Au(111) slab strained onto MoS2 at +0.84 eV,
  so every layer aligned to it was misplaced by that much (the MoS2 contact came out with its conduction band at E_F).
  Metals are now re-referenced first: each group of touching metal domains is shifted rigidly so that the Fermi level
  of its own block of the Hamiltonian, filled with its valence electrons, is at 0 (`metal_fermi_zero=True`, default;
  `LineupResult.metal_fermi_shift`; `zval=` overrides the valence table). Test
  `test_metals_are_referenced_at_their_own_fermi_level`.
- `ZeroFieldLineup(steps="neutrality")`: a gapped layer on a metal with no interior (only metal neighbours, deepest
  atom closer than twice the model's reach to the interface, e.g. a 2D monolayer) has its neutrality level read where
  the metal-induced gap states of the current alignment sit, so one pass depended on the model's arbitrary starting
  offset (Au|MoS2: 0.76-1.16 eV from three offsets). That layer's interior levels are now re-read on the aligned
  model until they stop moving (`neutrality_sc="auto"`, `neutrality_sc_tol=0.01` eV, `neutrality_sc_max=8`; flag
  `neutrality_self_consistent`); the other layers keep their raw readout and the interface-zone mismatch D stays the
  raw model's (`neutrality_steps(reread=, raw=)`). Au|MoS2: 1.03-1.07 eV from all three offsets, in 3 passes.
  Tried and rejected on the Cao Si/SiO2/{Y2O3, Al2O3}/HfO2/Ru gate stacks:
  - re-reading every layer: on an aligned model whose Fermi level crosses a thick layer's bands (a degenerate Si
    film) the occupied/empty split corrupts that layer's readout, and the iteration settled with the Si bands at E_F
    (`neutrality_sc=True` still does it);
  - re-reading a thin layer between a metal and another insulator (9 A HfO2): its interior picks up the metal's gap
    states at E_F, which inflate its dielectric constant in one stack only (pinning factor 0.85 -> 0.10), so the Si
    shift between the stacks fell from +0.5 to +0.2 eV. Such layers keep the single pass;
  - a first version that re-ran the whole lineup on its own output also re-measured D and did not converge.

Fixed (found on the Cao Si/SiO2/{Y2O3, Al2O3}/HfO2/Ru gate stacks):
- `planar_field(bound_charge="formal")` mixed charge models. A layer with no charge-balanced formal assignment (the Si
  film carrying its interface O; an O-rich annealed Al2O3) used the model's Loewdin charges, while its neighbours used
  formal charges, which are neutral by construction. The charge transferred at their interface was then counted on one
  side only, and the sheet bookkeeping turned it into a bound charge: -3.8 e/cell (-0.51 C/m^2) at Si|SiO2, and up to
  9 e/cell on the Y2O3 stack. Now one charge model serves the whole stack: if any layer has no formal assignment, every
  layer uses the model's charges (flag `formal_charge_undefined`). The fake sheet becomes +0.03 e/cell, below noise.
  It had passed only on the Al2O3 stack, where the Fermi level sits mid-gap in Si. Elsewhere the space-charge rule
  happened to hold it back. Test `test_one_charge_model_for_the_whole_stack`.
- A polar self-consistent field that did not converge was still applied, with only a `polar_not_converged` flag. On
  the fake 94 eV sheet the iteration diverged (potential spans of 500-1800 eV) and would have become the output
  Hamiltonian after 300 iterations. A non-converged field is no longer applied: the zero-field model is returned, and
  the flag gives the reason. The iteration stops early when the potential exceeds three times the bare field of the
  applied sheets (at least 20 eV), or when the residual has not fallen by 10% for 30 iterations. Tests
  `test_unconverged_field_is_not_applied` and `test_diverging_field_stops_early`.
- Layer band edges (`Domain.vbm`, new `Domain.cbm`, `vbm_offsets()`, the `long_range` summary) were read on either side
  of the model's global Fermi level. When E_F cut through a layer's band, the readout broke: on both raw Ru stacks
  E_F sits 0.06-0.09 eV inside the Si valence band, so the Si VBM read about 0.1 eV low. The CBM read the next valence
  state (0.93 eV off), which raised a false `fermi_level_outside_gap`. Now:
  - the edges are those of the layer's own states (>= 1x their even share on its interior; was 0.3x);
  - they are read at E_F only when that gap contains the layer's branch point, and otherwise from the widest gap next
    to the branch point (`group_levels(..., edge_window=2.0)`, record `edges`).
  With `steps="neutrality"` the aligned Hamiltonian is unchanged: the VBM readout cancels exactly from the level
  placement (Ru stacks: 5e-7 eV). Imposed steps (`steps={...}`) now use the correct VBM. On the Ru stacks the reported
  Si edges now match a direct readout of the returned Hamiltonian to 0.003 eV. Test
  `test_band_edges_do_not_depend_on_where_the_fermi_level_falls`. The polar-field benchmark is unchanged: 14 cases x 2
  charge models, same sheets, fields within 2e-5 eV.
  InterMat is scored on these reported edges (`vbm_offsets()`):

  | readout | vs r2SCAN | vs exp | non-polar vs r2SCAN / exp |
  |---|---|---|---|
  | before | 0.29 | 0.24 | 0.27 / 0.22 |
  | E_F fix only (threshold 0.3) | 0.32 | 0.24 | 0.25 / 0.22 |
  | E_F fix + threshold 1.0 (new default) | 0.34 | 0.23 | 0.24 / 0.18 |

  The polar/heterovalent pairs move by up to 0.7 eV. Their zero-field interfaces are metallic and E_F cuts their
  bands, so their old readout was arbitrary. `neutrality_opts=dict(edge_thr=...)` sets the threshold.

Fixed (found on the Si(100)|amorphous-TiSi contact of Dabral et al. 2018):
- `ZeroFieldLineup` classified a compound as gapped if its density of states had a low window anywhere in the energy
  window. Amorphous TiSi, a metal with 0.59 states/eV/atom at E_F, dips 5.6 eV down and was treated as an insulator,
  so the contact had no metal reference. Only a gap whose valence top lies within 1.5 eV of the domain's zero now counts
  (`GAP_NEAR_ZERO`; `gap_hint` moves the zero). Test `test_metallic_compound_with_a_deep_dip_is_a_metal`.
- A rigid domain (`rigid_domains`) touching a metal lost its band reference to the "metallized contact cell" test.
  That test looks for states within 0.3 eV of the raw model's zero, and a raw semiconductor film can sit there (Si
  0.2 eV above a-TiSi's E_F). The domain was then "not connected to a reference". Rigid domains are exempt: the test is
  for thin contact cells.

Added (experimental): `neutrality_steps(eps_split="own_gap")`, via `neutrality_opts=dict(eps_split="own_gap")`,
splits each layer's Kubo sum at its own midgap instead of at the global Fermi level. The default "global" counts other
layers' states inside a layer's gap (a Si conduction band, a metal's gap states) as final states and inflates oxide
dielectric constants: SiO2 3.05 vs 2.43, Y2O3 3.27 vs 2.57. `group_levels(eps_split={group: energy})` gives the same
control per group. On InterMat it is neutral: most pairs move by less than 0.01 eV (semiconductor S is small), and
the MAE is 0.34 / 0.25, non-polar 0.24 / 0.18. On the Cao Ru stacks it lowers the Si bands by 0.13 (Y2O3) and 0.23 eV
(Al2O3), and the Si midgap shift between the stacks goes from +0.55 to +0.44 eV, the paper's value. It stays opt-in:
one stack pair is not evidence enough to change the calibrated default.

### Added — band alignment of heterostructures (`tailwater.lineup`, `tailwater.neutrality`)

`ZeroFieldLineup` restores the macroscopic potential a local Hamiltonian cannot
represent: it finds the layers and interfaces of a structure (any geometry),
flattens each layer onto one level and sets the level steps, returning an aligned
`SparseHR` for bands, DOS, LDOS and NEGF, plus a report with every step, the
transitivity residual of closed loops, and validity flags.

`steps="neutrality"` replaces the model's own (compressed) interface steps by
screened charge-neutrality steps, `VB_B - VB_A = N + S*D`:

- `N`: branch-point alignment of the layer interiors, read from projected eigenstates;
- `D`: the model's branch-point mismatch in the interface zone;
- `S`: Moench's pinning factor from in-situ clamped-ion dielectric constants (a
  tight-binding Kubo sum per layer).

Zone and interior groups are taken in each layer's stoichiometry. Everything comes
from the model; nothing external enters.

Results on Tailwater V4:

- InterMat Table 2 (21 valence-band offsets): MAE 0.29 eV vs r2SCAN and 0.24 eV vs
  experiment, against 0.44/0.45 for the default steps.
- Cao et al. 2025 Si/SiO2/{Y2O3, a-Al2O3}/HfO2/Ru Fermi-level swing: +0.41 to +0.69 eV
  on stacks with 14–21 Å SiO2 or clean, fully bonded interfaces. The paper gives
  0.44 eV at the Si midgap; experiment gives ~0.5 V.

Interior and zone groups:

- Species below 10% of a layer (foreign atoms merged in at an interface) are left out
  of its stoichiometry.
- A layer's interior is taken away from both its interfaces and any H-passivated face.
- Without this, a few interface O merged into a Si film pulled the Si interior across
  the whole film. That made eps_Si about 2 and put Si 0.6 eV too low.

`steps={(a, b): value}` imposes known valence-band steps instead.
`Domain.vbm` and `LineupResult.vbm_offsets()` report eigenstate valence-band maxima.
The printed `vb` is a DOS-threshold edge that sits up to ~1 eV below the VBM.

New flag `fermi_level_outside_gap`: raised when the aligned bands put a metal's
Fermi level inside a gapped layer's band. That implies charge transfer the
zero-field model omits.

Known limits:

- Layers thinner than about 9 Å have no interior. On a single SiO2 period the swing
  is lost.
- Structural gap states enter the neutrality levels.
- The model's conduction-band errors (Si, II–VI) carry into `N`.

## [0.11.1] — 2026-09-23

### Fixed — orbital-resolved DOS could not name species on a non-V4 response

The server writes `active_projections` into `meta.json` **only for the V4
family**, so a `?model=V2.0` response — or anything produced before that field
existed — carries no slot metadata at all. `local_dos(..., by="species")` then
had nothing to name an element with and put every orbital into a single group
called `"?"`, which reads as "the function is broken" rather than "tell me the
elements".

The `.win` returned with every response does carry it: the atoms block gives
the per-atom element order, the projections block the shells per element. New
`active_projections_from_win()` (exported from the package root) turns those
into the same per-atom slot listing the server emits, and the LDOS entry points
now take `win=` and, when the model was loaded from a path, look for the bundle's
own `meta.json` and `input.win` automatically — so an ordinary API result works
with no extra arguments.

When species still cannot be resolved, `by="species"` now raises and names the
two ways to fix it instead of returning a `"?"` group. `by="atom"` and
`by="shell"` never needed element symbols and are unchanged.

## [0.11.0] — 2026-09-23

### Added — local density of states (`tailwater.ldos`)

`local_dos` and `ldos_map`: DOS resolved by atom, species, orbital shell, or an
arbitrary `select` predicate, plus the per-atom spatial weight at an energy.
Sparse-native, and `method="auto"` picks exact projections
(the squared eigenvector amplitude on each group) below 4000 orbitals or KPM with
group-restricted probe vectors (estimating `Tr[P_g delta(E-H)]`) above. The
group curves sum to the total DOS and each integrates to its own orbital count —
validated on MgSe (species curves vs `BulkDOS`: 2e-13; exact vs KPM: 0.004 states
of 16). `LDOSMapResult.figure` is a matplotlib 3D scatter, and `.to_xyz()` writes
an extended XYZ with the LDOS as a per-atom property for OVITO.

`orbital_weights` gives the per-ORBITAL spectral weight at an energy (exact from
the eigenvectors, or KPM with deterministic delta probes on a chosen subset), and
`ldos_volume` renders those weights as a real-space field,
`rho(r) = sum_g w_g(E) G_sigma(r - r_g)`. With a lattice the field is built on one
unit cell with periodic image summation, so it integrates back to the total DOS at
that energy (0.1% low from the 4-sigma cutoff); nearest-image-only loses 0.7%.
`.to_cube()` writes a Gaussian CUBE — volumetric data plus atoms, with the true
skewed voxel vectors — which OVITO, VESTA, VMD and py3Dmol read directly. The
matplotlib slice panel falls back to fractional axes on a skewed cell, since the
grid axes are the lattice vectors. `ldos_sweep` renders several energies on a
shared colour scale. New `examples/11_local_dos.py`, with an optional scripted
OVITO isosurface render that no-ops when OVITO is absent.

Physics check on MgSe: at -1 eV the weight is Se-p (1.50 states/eV) and the field
peaks exactly on the Se site; at +3 eV it is Mg s'/p' (0.40) — i.e. the conduction
band is carried by the V4-added shells the 18-slot basis did not have.

### Fixed — density of states (both numerical cores were wrong)

- **KPM moments (`_kpm_1d`)**, which `BulkDOS` and `SurfaceSpectralDensity` both
  depend on, had four independent defects: `mu_0` was hard-set to 1 while every
  other moment sat on the trace scale (so each even moment was off by
  `(psi-norm minus one)`); the odd-moment doubling relation was paired with the wrong
  vector, shifting every odd moment by two slots and making `mu_3` a verbatim
  copy of `mu_1`; the loop bound left the last two moments at zero; and the
  probe vectors were drawn with `torch.rand(..., dtype=complex128)`, which
  returns COMPLEX uniforms, so `exp(2*pi*i*u)` carried a random magnitude and
  the estimator converged to 0.0796x the trace. Net effect on a real model
  (Si, 16 orbitals): the DOS integrated to 0.05 of the state count, went
  negative (min -0.48), and peaked 17 eV from the true maximum. Now the moments
  reproduce exact traces to the stochastic floor and the DOS satisfies the sum
  rule to 3 decimals on Si, MgSe, Cu and a 208-orbital supercell.
  Pinned by `tests/test_kpm_dos.py`, which checks the moments against explicit
  `Tr T_n(H~)`, compares the KPM DOS to diagonalisation + smearing (2-3% at a
  common viewing resolution), and asserts non-negativity and the sum rule. Each
  of the four defects was reintroduced to confirm the suite actually catches it.
  `_kpm_1d`'s **normalization contract is now documented**: moments stay on the
  trace scale, `mu_0` is computed as `<psi|psi>` rather than assumed, and
  normalizing is the caller's job. That is what lets one recursion serve
  `BulkDOS` (all orbitals -> states/eV/cell, the same units as the exact path),
  `SurfaceSpectralDensity` (a surface layer), `local_dos` (an orbital group) and
  `orbital_weights` (a single orbital). A `1/N` inside the recursion would be
  wrong for the last three — off by N for `orbital_weights` — and would leave
  `BulkDOS`'s two engines on different scales.
- **Lopez-Sancho decimation** (`_recursion_torch`, `_recursion_torch_batched`),
  used by `SurfaceGreensFunction` and `FermiArcMap`: the bulk term accumulated
  `HB + HL + HR` instead of the two increments, injecting an extra copy of the
  on-site block every iteration. The recursion still looked converged, at a
  surface spectral density 33% above the Sancho-Rubio reference. Now matches
  that reference to 0.0% at every iteration count.
- **`NN` now means a maximum, and its default rose 5 -> 30** on
  `SurfaceGreensFunction` and `FermiArcMap`. This is a direct consequence of the
  fix above and is a **behaviour change worth re-running old surface results
  for**: the inflated `HB` used to over-suppress g = (z-HB)^-1, which killed the
  increments and made the recursion look converged after a handful of steps. With
  the correct bulk term it genuinely converges — in 12-15 iterations — and the
  old `NN=5` turned out to be 42-136% off the converged surface spectral density
  on random 4x4 blocks (`NN=8` up to 39% off). Truncating early does not
  approximate a semi-infinite lead; it models a finite one of 2^NN layers.
  Both recursions now take a `tol` (default 1e-10) and exit as soon as the
  inter-layer couplings are negligible, so the raised ceiling costs nothing on
  easy k-points; measured end-to-end it is ~3x the old (wrong) cost.
  Pinned by `tests/test_lopez_sancho.py`, which checks against a numpy
  transcription of the validated reference in
  `ru_interconnect/scripts/negf_qttools.py::surface_gf_ls`, asserts stability
  from NN=20 to 40, and asserts that NN=5 still visibly differs — if that ever
  stops being true, the recursion has been over-damped again.
- KPM reconstruction no longer evaluates on the spectral edge, where the
  `1/sqrt(1-x^2)` factor diverged (a window reaching the band edge returned 1e95),
  and the spectral bounds are now scanned over every k-point for models small
  enough that this is cheap — sampling them could underestimate the range and
  send the Chebyshev series exponentially divergent.

### Changed — the exact DOS now integrates by tetrahedra, not Gaussian smearing

`BulkDOS(method="exact")` and `local_dos`'s exact path default to the **linear
tetrahedron method** (Lehmann & Taut; Blöchl, Jepsen & Andersen, PRB 49, 16223):
each mesh microcell is split into six tetrahedra along its shortest reciprocal
body diagonal, the bands are interpolated linearly inside each, and the
piecewise-quadratic DOS is summed analytically. New public `tetrahedron_dos()`.

There is no broadening parameter, which is the point:

- **A gap stays exactly empty** — 5e-13 states/eV inside MgSe's 2.29 eV gap,
  against 2.3e-3 of pure artifact from Gaussian smearing at sigma = 50 meV.
- **Van Hove singularities keep their shape** rather than being rounded off.
- **k-convergence is much better**, because the error belongs to the mesh rather
  than to a width someone picked. MgSe against a converged reference at 0.1 eV
  viewing resolution: 7.0% / 2.0% / 1.6% at 4^3 / 8^3 / 12^3, versus a Gaussian
  that stalls at 10.3% (sigma 0.05) or 54.6% (sigma 0.20) no matter how many
  k-points are added. On simple-cubic tight binding at 8^3 the tetrahedron result
  is 65x closer to the converged DOS than Gaussian smearing at sigma = 0.05.
- **States are conserved to machine precision** (34.000000001 of 34,
  208.000000 of 208, 16.000000000 of 16) at any energy-grid density, where the
  Gaussian path drifts at the 1e-3 level.

Cost is unchanged — both paths are dominated by the eigensolve.

Two implementation points worth knowing, both of which were wrong in the first
attempt and caught by the sum rule:

- The **integrated** DOS is accumulated on the bin edges and differenced, rather
  than sampling D(E) at the grid points. Point sampling silently loses any band
  flatter than the energy grid (it falls between samples); differencing n(E)
  makes it deposit its full weight into one bin, which is also the honest
  rendering of a flat band at that resolution.
- A tetrahedron interval thinner than one bin has its `n` evaluated in **factored**
  form rather than through the expanded cubic. The expanded coefficients grow as
  1/width^3 while the value stays of order V, so letting them into a shared
  accumulator destroys the significant digits of every other tetrahedron — this
  showed up as a state deficit that *grew* as the energy grid was refined.

Gaussian smearing remains available and is selected automatically when you pass
`sigma=` or `resolution=` (so existing calls are unaffected), or explicitly via
the new `smearing=` argument. The tetrahedron method needs at least 2 k-points in
every direction; `"auto"` falls back to smearing with a printed note on a mesh
with a collapsed direction, while an explicit `smearing="tetrahedron"` raises.

### Changed — DOS usability and cost

- `BulkDOS` gained `method="auto"`, `"exact"` or `"kpm"` and defaults to **exact
  diagonalisation** below `exact_max_orbitals=4000`. KPM is an O(N) method for
  large cells; on a primitive cell it was both slower and coarser (Cu: 5.9 s at
  87 meV resolution vs 0.15 s and exact). The two paths agree to <0.5 states.
- `resolution=` (eV) sets the moment count from the spectral width instead of
  leaving `NC` to mean whatever it happens to mean. These models carry semicore
  states — Cu spans 146 eV — so the old `NC=2048` default bought only ~0.2 eV
  near E_F.
- KPM now uses one global rescaling for the whole k-mesh, so moments are averaged
  and reconstructed ONCE rather than running an `[N_tilde x NC]` cosine transform
  per k-point: 2.4 s -> 0.1 s on a 4^3 mesh.
- The rescaling is centred on the spectrum (`(H-b)/a`) rather than divided by
  `max abs(E)`, which on an asymmetric spectrum recovers up to 1.6x resolution free.
- `BulkDOS` accepts a `SparseHR`, an `.npz` path, or a `pathlib.Path` — and keeps
  a sparse model sparse. Converting one to `tbmodels` builds a dense block per
  R-vector (2.1 s at 208 orbitals, minutes at 1664); `SparseHR.Hk` is 1.6 ms.
- `run()` reports the sum rule against `num_wann`, so a normalization or
  windowing error is visible rather than plausible.
- Removed the `set_sparse(True)` calls: `tbmodels.hamilton()` densifies regardless,
  and the flag made each call re-cast every H(R) block.

### Performance

Profiling the corrected DOS paths found the time going almost entirely to things
that were not the physics. Measured on a 208-orbital Cu supercell, 4^3 k-mesh:

| | before | after |
|---|---|---|
| `BulkDOS` exact, 4000 energies | 1.09 s | **0.58 s** |
| `BulkDOS` KPM, `NC=4000` | 6.91 s | **2.63 s** |
| `SparseHR.Hk` (208 orbitals) | 14.6 ms | **1.6 ms** |
| `SparseHR.Hk` (1664 orbitals) | 46.1 ms | **16.8 ms** |
| Gaussian broadening step | 203.6 ms | **0.6 ms** |

- **`SparseHR.Hk` caches the CSR structure.** The sparsity pattern of H(k) does
  not depend on k — only the values do — but every call rebuilt it through a COO
  matrix, and `csr_sort_indices` alone was as expensive as the eigensolver. The
  pattern is now assembled once and the values scattered into it with `bincount`,
  which speeds up every k-loop in the package, not just the DOS. Verified
  identical to the previous construction to 7e-15.
- **New `broaden()`** bins levels onto a fine internal grid and convolves once,
  instead of evaluating a Gaussian for every (energy, band, k) triple — which had
  been over half the cost of the exact path. The deposit is linear (cloud-in-cell)
  and the filter width has the deposit's own variance removed, so a flat,
  delta-like band lands in the right place: nearest-bin binning displaced it by up
  to half a bin, costing 1.4% of the peak height, now 0.06%. `local_dos` uses the
  same accumulator, so exact LDOS and `BulkDOS` now agree to machine precision
  rather than to the binning error.
- **KPM moments run on scipy CSR on CPU** rather than `torch.sparse.mm`, which was
  91% of the KPM time across 16,000 matvecs (0.167 vs 0.559 ms per call; complex64
  buys another 15%). The torch path is still used on GPU.

What is left is the irreducible part: the exact path is now 76% LAPACK `eigh` and
13% H(k) assembly, with broadening down at 1.8%.

### Fixed — `to_kwant` and `to_pb` built H(-k) from a sparse model

Both sparse builders handed the downstream package `H(R)` where that package's
hopping argument means the *opposite* direction: kwant's `HoppingKind(R)` value
is `<site+R|H|site>`, and pybinding's `(R, o_i, o_j, v)` places `v` between
`o_i` at the origin and `o_j` in cell `R`. The assembled system was therefore
`H(-k)`.

Nothing downstream complained, because **every model we serve is time-reversal
symmetric**, and for those `eig H(k) == eig H(-k)` — so band structures, DOS and
transmissions were all correct. What was wrong is everything built from the
*eigenvectors*: Berry curvature, AHC/SHC, Chern numbers, all sign-flipped. And
`output_format="auto"` sends every cell of 30+ atoms down the sparse path, so
the large systems most likely to be used for Berry-phase work were exactly the
ones affected.

The dense path (`client._to_kwant_method`) has always produced `H(+k)`; the
sparse path now agrees with it and with `Hk()`. Measured on a deliberately
TRS-breaking model where the two conventions differ by 3.17 eV: kwant now
matches `H(+k)` to 3.6e-15, pybinding to 4.4e-6 (its float32 floor).
Pinned by `tests/test_kwant_convention.py`, whose fixture asserts it actually
breaks TRS — otherwise the test could not tell the conventions apart.

### Fixed — orbital positions reached tbmodels as Cartesian, not reduced

`SparseHR.positions` is Cartesian (Angstrom); tbmodels documents `pos` as
"positions of the orbitals, in reduced coordinates". Both the sparse
(`SparseHR.to_tbmodels`) and the dense (`build_hr_model`,
`build_hr_model_fast`) builders handed the Cartesian numbers over verbatim —
the dense module docstring even described that as intended. Every Wannier
centre was therefore wrong: **up to 14.7 A on a 33 A cell**, and tbmodels'
`_map_to_uc` then wrapped those bogus reduced coordinates back into the unit
cell, rewriting hoppings to match.

Eigenvalues are invariant under all of it — verified **bit-identical** before
and after on a real served model — which is exactly why band structures, DOS
and transmission never showed a thing. What it breaks is everything that reads
the centres: WannierBerri Berry curvature / AHC / SHC, and any `convention=1`
Hamiltonian. Together with the `to_kwant`/`to_pb` sign fix above, that is the
whole Berry-phase path corrected in this release.

Note the package's *consumers* were right all along — `client.py` documents
"tbmodels stores `self.pos` in fractional coordinates" and converts
`pos_cart = pos_frac @ LM` — so only the producers needed fixing. Pinned by
`tests/test_positions.py`, which compares the centres modulo a lattice
translation; a "positions lie in [0,1)" check does NOT catch this, because
`_map_to_uc` wraps the Cartesian numbers into the cell too.

### Fixed — `occupied_from_target` reported the gap BELOW a VBM-referenced model

When the energy reference sits exactly on a band edge — which is the served
convention for gapped systems, `"VBM = 0"` — two band boundaries satisfy the
"gap straddles the reference" test: the gap below the reference (whose
conduction edge is at it) and the gap above it (whose valence edge is at it).
The loop took the first, i.e. the gap below. On the spectrum
`[-5,-5,-3,-3,0,0,1,1]` at `reference = 0` (true `n_occ` 6, gap 1.0) it returned
`n_occ = 4, gap = 3.0` — a confident, wrong answer, flipping exactly at the
1e-6 edge pad. The reference *is* the valence-band maximum, so the gap above it
is the correct one; the search now keeps the last match. The logic moved to
`_gap_straddling_reference` so it can be tested directly
(`tests/test_fermi_gap.py`). `fermi_from_Hk` counts band indices and was never
affected — it remains the safe path.

### Fixed — two H(R) half-storage bugs, both silent

Found by an audit of the modules the DOS/surface work had not touched. Both
produced plausible output, and both were hidden by the obvious spot-check.

- **`surface_charge` left the on-site block at half.** tbmodels stores a
  *reduced* H(R) — the physical Hamiltonian is
  `H(k) = sum_R (M_R e^{+ikR} + M_R^dag e^{-ikR})`, and that sum includes R = 0,
  so the stored on-site block is exactly half the real one. The hermitian
  completion skipped R = 0, which looks right (`-R == R` there, so completing it
  seems to write the same key twice) but leaves every H(k) short by `h0^dag`.
  Against `tbmodels.hamilton`: **3.3 eV on Si, 37.8 on MgSe, 56.7 on fcc Cu**;
  now 1.6e-14 / 1.6e-13 / 2.1e-13. Occupied counts went with it — MgSe reported
  24.70 bands below E = 0 against a true 26.00, i.e. **1.3 electrons per cell**,
  now exact. This affected every `surface_charge_density` / `load_hr` result.

  Two things failed to catch it, both worth remembering: `H_of_k`'s closing
  `0.5*(H + H^dag)` is a no-op because the half-block is already hermitian, and
  `supercell_self_check` compares two Hamiltonians built from the same dict, so
  the error cancelled and it reported ~1e-15 — reading as validation.

- **`SparseHR.hr_dict` dropped one half of each +-R pair.** It assigned
  `out[R] = M` where it had to accumulate. The forward-only invariant is per
  ENTRY `(i, j, R)`, not per R-shell — `(0,1,+x)` and `(1,0,-x)` are different
  matrix elements, so both shells are legitimately populated (si 8 such pairs,
  mgse 6, cu222 16). Visiting shell `R` deposited `M^dag` into `out[-R]`; later
  visiting `-R` overwrote it. The result was a non-hermitian H(R) family whose
  sum missed `Hk` by **3.9 eV on a 208-orbital cell** — while **fcc Cu, which
  has no such shell pairs at all, stayed exact**, so the natural small-metal
  spot-check passed. `Hk` was never affected (it sums per entry, never per R).
  `hr_dict` now satisfies `H(-R) == H(R)^dag` exactly and reproduces `Hk` to
  1e-13.

Both are pinned by `tests/test_hr_conventions.py`, which builds a model with
both shells of a +-R pair populated *without* violating the per-entry invariant,
and asserts that configuration is actually present — so the coverage cannot
silently lapse.

### Added — sparse-native surface Green's function and Fermi arcs

`SurfaceGreensFunction` and `FermiArcMap` now take a `SparseHR` or an `.npz`
path and never build a slab. The Lopez-Sancho blocks are partial Fourier sums of
the **bulk** H(R) at fixed perpendicular index,

    h_n(k_par) = sum_{R : R_perp = n} H(R) exp(2 pi i k_par . R_par)

so for a principal layer of L cells `H00[a,b] = h_(b-a)` and
`H01[a,b] = h_(L+b-a)`. The old route converted to tbmodels, reoriented, built a
`thickness`-cell supercell and densified a `(thickness*nw)^2` matrix per
k-point — to keep two `2nw`-square blocks of it.

What this buys, measured: block construction 4.4x faster per k-point and setup
41x faster at 208 orbitals; and at 1664 orbitals, where the tbmodels conversion
is the documented wall, setup is 0.42 s against a 9984x9984 dense slab that
would be **1.6 GB per k-point**. Note it does *not* speed up a full run —
Lopez-Sancho itself dominates once the blocks exist (~100 s for a 12-k,
21-energy sweep at dim 832) — so the win is the removed conversion wall and the
removed dense intermediate, not wall-clock.

Agreement with the tbmodels route is machine precision: blocks to ~1e-15 eV on a
113 eV Hamiltonian, full `SurfaceGreensFunction` spectra to 4.7e-14, `FermiArcMap`
to 3e-16 — for the identity surface and for cell-enlarging surface matrices
(det 2 and 3) alike. `SurfaceSpectralDensity` still builds a slab, because its
KPM recursion needs the whole slab Hamiltonian rather than two blocks of it.

Pinned by `tests/test_surface_sparse.py` (8 tests on a synthetic model, no data
files), including that the half-storage expansion matches `SparseHR.Hk` exactly —
dropping the conjugate half or double-counting `on_site` both fail it.

### Fixed — FermiArcMap could not plot an fcc primitive cell

The map's plot coordinates were the Cartesian *x* and *y* of each k-point, but
the surface BZ is spanned by b1 and b2 and that plane is not the Cartesian
xy-plane unless a3 happens to be perpendicular to a1 x a2. On an fcc primitive
cell b1 = (-1.15, 1.15, 1.15) and b2 = (1.15, -1.15, 1.15) have **exactly
anti-parallel** in-plane parts, so the whole 2D grid projected onto a line and
`griddata` died inside Qhull with "initial simplex is flat" — i.e. `FermiArcMap`
raised for any such cell at the default surface, regardless of grid size. The
coordinates are now the projection onto an orthonormal basis of span(b1, b2),
which is exact for any cell and reduces to kx/ky for an orthogonal one.

### Fixed — the surface calculators

- **`thickness` other than 6 crashed.** `SurfaceGreensFunction` and `FermiArcMap`
  read the inter-layer coupling as `Ham[2n:4n, 4n:]`, which is only square when
  the slab is exactly 6 cells; 7, 8 or 10 raised a tensor-size error from inside
  the recursion. The slice is now bounded to one principal layer
  (`4n:6n`), and every thickness >= 6 gives bit-identical results, as it must —
  those blocks come from the slab interior and do not depend on how much slab
  sits behind them. Thinner slabs now raise a ValueError naming the reason
  instead of mis-slicing.
- **The 2-cell principal layer is now checked.** Lopez-Sancho is only exact when
  no hopping reaches past the adjacent principal layer. A model that hops 3+
  cells along the surface normal silently had those terms dropped; it now warns.
  Real models do this: an fcc Cu cell carries |R_perp| = 3 hoppings at 0.49% of
  the largest matrix element.
- `SurfaceSpectralDensity` no longer picks its Chebyshev rescaling per k-point
  from `|eigsh(tol=0.25)| + 0.5`. That left a 0.66% margin against divergence on
  a 76 eV slab spectrum — and `tol=0.25` only promises 25%. It now scans a few
  k-points once (the slab spectrum moves by ~0.001 eV across a path) and
  **centres** the window, `(H-b)/a`, the same fix `BulkDOS` got: MgSe's
  [-75.7, 10.1] eV span makes the uncentred half-width 1.7x the centred one, so
  the same moment count now buys 467 -> 274 meV resolution.
- The top and bottom surfaces share **one** Chebyshev recursion instead of
  running two over the same `H`. They differ only in the probe vector, and the
  profile put sparse matrix products at half of total runtime. Measured
  1.50 s -> 1.05 s on a 24-point path even including the new bounds scan;
  per unit of resolution the saving is ~3x.
- Dropped the `set_sparse(True)` calls from the three surface constructors —
  `tbmodels.hamilton()` densifies regardless and the flag made every call
  re-cast each H(R) block. (The 0.11.0 note above removed these from `BulkDOS`
  only; these three were missed.)
- Corrected a comment claiming the position-flattening before slab construction
  was cosmetic and that "KPM doesn't use them". It is load bearing: it is what
  makes `supercell` place cell *j* at fractional *j/thickness*, which is how the
  surface probe selects a single layer and why the orbital ordering is
  cell-major (which the Lopez-Sancho block slicing then relies on).

### Changed — sparse is the native format for analysis

The API returns a dense HDF5 only for small systems; anything sizeable comes back
as a sparse `wannier90_hr.npz`, so the analysis path must not depend on the dense
model. A new `_HSource` gives every k-space entry point H(k) straight from
`SparseHR.Hk` (CSR, ~15 ms) instead of `to_tbmodels` (a dense block per R-vector:
2.1 s at 208 orbitals, over 10 minutes at 1664).

- `BulkDOS`, `compute_band_edges`, `align_to_vbm` and `BandStructure` now accept a
  `SparseHR` or an `.npz` path and stay sparse end to end. `align_to_vbm` returns
  the same type it was given (a shifted `SparseHR` for sparse input, where the
  shift applies directly to `on_site` — no tbmodels R=0 double-counting factor).
- The slab-based calculators (`SurfaceSpectralDensity`, `SurfaceGreensFunction`,
  `FermiArcMap`) still build their supercells through tbmodels.

### Fixed — band-edge extraction on a VBM-referenced model

`compute_band_edges` split the spectrum by strict sign, which fails exactly when
the zero sits ON a band edge — the normal case for this output, since gapped
systems are served VBM-referenced. Degenerate partners landing microscopically
above zero were read as conduction states, collapsing a 2.29 eV gap to 0.001 eV.
States within `ref_tol` (1e-5 eV) of the reference now count as occupied, and a
new `n_occ=` argument takes the band-index boundary, which is exact regardless of
where the zero sits. Worth using whenever the zero may not lie in the gap: on a Si
model whose zero falls inside the valence manifold, the heuristic reports a 0.60 eV
gap between two valence states where `n_occ=8` gives the true 0.34 eV.

Support for the **V4 model family** (26 spinor slots per atom: the legacy
s,p,d 18 plus s'/p' for the 16 danger elements Na Mg K Ca Co Ni Cu Zn Rh Pd Ag
Cd Ir Pt Au Hg). The API serves V4 by default from the FT-Epoch-8 checkpoint,
so a danger-element cell now returns more bands than V2.0 produced; read
`active_projections` from the response `meta.json` rather than assuming 18
slots per atom.

### Added
- `HeadsOnlyV4`, `data_family_of` and `default_heads_checkpoint_for` are now
  exported from the package root (previously importable only by module path).
- `HeadsOnly_V4.pth` rebuilt from the served **FT-Epoch-18** backbone (the model
  `api.tailwater.io` serves as of 2026-09-23). A head built for a different
  backbone is silently wrong — verified at 0.000 eV against the served model,
  where the warmstart head is 77 eV off and the FT-Epoch-8 head, against this
  backbone, is 0.085 eV on the edges and 0.469 eV on the on-site block. A
  checkpoint and its head must always move together.
- `restrict_orbitals(..., active_projections=...)` accepts the server's own
  per-atom slot listing, which is authoritative; without it the basis width is
  inferred from `num_wann` (18-slot first, then the enlarged layout).
- `build_active_mask(..., norb=)` and `build_edge_targets_from_hr(..., norb=)`;
  `infer_active_orbitals_from_hr(..., norb=)`.

### Fixed
- **`multi_finetune` silently mis-masked V4 graphs.** `node_features[:, 109:127]`
  is a valid slice on a 26-wide graph, so the active mask was written into the
  legacy slots while the s'/p' flags kept whatever the API had set — no error,
  wrong target. Every width-bound site (mask, edge targets, VBM alignment,
  head-output reshapes, orbital counting) now derives the width from the graph.
- **`orbitals.restrict_orbitals` rejected every V4 model** ("orbital
  bookkeeping mismatch"), which blocked the entire `head_checkpoint=`
  auto-restriction path for V4. The slot table now covers s'/p' (spelled
  `s2`/`p2`, also accepted as `s'`/`p'`).
- **`fermi` left V4 orbitals unlabelled.** The per-orbital labelling loop ran
  over a hard-coded 18 slots, so slots 18-25 kept `elem_of = shell_of = None`
  and surfaced as a `KeyError` in `per_atom_occupation` / a confusing failure
  in `Occupancy.extrapolate`. `n_occ`, `filling` and `gap` were unaffected.
- `infer_active_orbitals_from_hr` now refuses ambiguous per-atom counts on an
  enlarged basis (16 reads as p+d legacy or s+p+s'+p' enlarged) instead of
  guessing; pass `active_orbitals` explicitly in that case.
- **`data_family_of` guessed "legacy" for anything that was not a graph.** It
  reads `node_features` off the argument, so a plausible mis-call —
  `default_heads_checkpoint_for("V4")`, a path string, an embeddings dict —
  silently returned the LEGACY head rather than the V4 one. A head from the
  wrong backbone is wrong by tens of eV and reports nothing (the 0.9.7
  incident), so it now raises `TypeError` instead of falling through.

## [0.10.3]

### Fixed
- **Auto k-path discontinuities** (`bulk_band_structure` / `BandStructure.auto`):
  at every seekpath path break the previous branch's endpoint was silently
  *replaced* by the next branch's start — the node labelled `U|K` carried K's
  coordinates — so one segment per junction was sampled along the wrong chord
  (fcc: X–K plotted where X–U belongs, up to ~0.9 eV off in Cu) and every
  junction rendered as a continuous line. Breaks now keep both endpoints, get
  zero x-width and no interpolated samples, draw as real line breaks, and
  share a merged `A|B` tick. Reported by J. Vaitkus (RMIT).
- **Band-path x-axis normalization**: path distances (and per-segment sample
  budgets) are now measured with the model's Cartesian reciprocal vectors
  instead of fractional coordinates, so segment widths and band slopes
  (effective masses) are metrically correct in anisotropic cells.
- **Label rendering**: seekpath labels such as `H_2` / `S_0` render as proper
  subscripts; GAMMA/SIGMA/DELTA/LAMBDA render as Greek letters.
- **Non-primitive inputs**: auto-path k-points are mapped into the input
  cell's reciprocal basis via the rotation-free spglib cell relation
  (`f_input = f_prim · P⁻ᵀ`). Supercell inputs warn that bands are
  zone-folded; a different primitive setting is re-expressed exactly; a
  merely rotated primitive cell needs (and gets) no mapping. New `symprec`
  passthrough on `bulk_band_structure` / `BandStructure.auto` for structures
  with truncated lattice parameters (seekpath symmetry misdetection).

### Added
- `generate_k_path(..., breaks=...)` — zero-width junctions; returns an extra
  `sample_breaks` array when `breaks` is passed (3-tuple return unchanged
  otherwise).
- `bulk_band_structure(..., breaks=...)` for manual discontinuous paths.
- `BandStructureResult.breaks` / `.sample_breaks` fields.

## [0.9.10]

### Added
- **Fermi level / VBM reference from a predicted H(R)** — new `tailwater.fermi`.
  The network predicts `H(R)`, never the Fermi energy; `fermi_from_Hk(H, symbols,
  zval, ...)` fixes it by the electron count — sum the pseudopotential valence
  charges over the atoms, fill the predicted spectrum, and reference to the VBM
  (gapped) or the Fermi level (metal). Works for any system size (the electron
  count scales with composition). `zval_table_from_pseudo(dir)` builds the
  per-element `z_valence` table from a folder of UPF pseudopotentials (warns on
  non-SOC pseudos for the spinful `n_occ = n_elec` convention). Returns a
  `FermiResult` with `n_occ`, the chemical potential, VBM/CBM, gap, a `gap_scan`
  diagnostic, and the VBM-shifted spectrum. For a downfolded model (see below)
  pass `n_occ=` explicitly — the electron sum overcounts a restricted manifold.
  `occupied_from_target(graph)` reads a fine-tuned graph's TARGET H(R) and reports
  how many orbitals are occupied (via the band gap straddling the E_F/VBM=0
  reference), plus the intensive `filling = n_occ/num_wann` and an `.extrapolate(
  num_wann_large)` helper — so you can read `n_occ` off small fine-tuning cells
  (e.g. WSe2 W:d/Se:p → 28/44) and scale it to a large downfolded system
  (762 atoms → 3556/5588) for `fermi_from_Hk(..., n_occ=...)`.
- **Reduced-orbital heads: automatic orbital restriction** — new
  `tailwater.orbitals`. When a head is fine-tuned on Wannier data that used a
  restricted projection (e.g. `W: d`, `Se: p`), the head still trains on the API's
  FULL-projection backbone features and the reduced set is applied only as an
  orbital *selection* at assembly. `restrict_orbitals(shr, symbols, {...})` selects
  that sub-block of the returned full H(R) — bit-identical (0.0 meV) to Wannierising
  in the reduced basis. Stamp the projection into the head once with
  `set_head_projections(head, {"W": ["d"], "Se": ["p"]})` (or
  `projections_from_win(win)`), and `tw_api_call(head_checkpoint=...)` then
  **restricts the returned `H(R)` automatically** — no server change required.

## [0.9.9]

### Added
- **Server-side custom-head application** — `tw_api_call(..., head_checkpoint=...)`
  uploads YOUR fine-tuned HeadsOnly checkpoint alongside the structure; the server
  runs the backbone (chunked for large systems) with your head swapped in and
  returns the resulting sparse `H(R)`. This is the way to get a fine-tuned
  Hamiltonian for a system too large to egress per-edge embeddings for (the
  `project=True` path can allocate multiple TB and OOM). The per-edge embeddings
  never leave the server. Only the sparse `H(R)` mode honors it — the head is
  rejected (`ValueError`) with `project`/`return_embeddings`/`return_input`/
  `return_graph_output`, or with `output_format="hdf5"`.
- The client fails **loudly** against a server that doesn't support the feature:
  before uploading, it probes the API's `/openapi.json` and raises `RuntimeError`
  if the `head` field is absent (an old or rolled-back server would otherwise
  silently drop the head and return the *deployed* head's Hamiltonian). Missing
  head file → `FileNotFoundError`.

### Notes
- Requires a server built on/after 2026-07-12 (image tag `custom-head-2026-07-12`).
  The head's `irreps_in` must match the backbone that will run it — rebuild the
  head from the matching model version (`?model=`) if it was trained elsewhere.

## [0.9.8]

### Added
- **VBM alignment for semiconductors/insulators** — a two-pass energy reference
  for multi-material targets. New `prepare_finetune_targets_from_directory_vbm(...)`
  runs the normal directory walk (pass 1: shift each material so E_F = 0), then a
  second pass that, for every gapped material, computes the valence-band maximum
  and shifts the graph so **VBM = 0**. Metals/semimetals are left at E_F = 0. The
  reusable single-graph step is exported as `align_target_to_vbm(item, ...)`. The
  VBM shift touches the same on-site diagonal the Fermi shift does, so it composes
  exactly (net offset `fermi_shift + vbm`) and is a rigid translation that
  preserves all gaps (verified to ~1e-5 eV on BaTiO₃).
- The metal/insulator decision uses a **`min_gap` threshold (default 0.1 eV)**, not
  just `gap ≤ 0`: a metal/semimetal sampled on a finite k-mesh shows a *spurious*
  gap (band-touching points fall between grid points — bulk Sb's apparent gap only
  shrinks 0.24→0.02 eV from 4³→12³ without closing), so a threshold is required to
  separate true gapped systems from the artifact. Default VBM search mesh is
  `(6,6,6)`; both are tunable (`vbm_k_mesh`, `vbm_min_gap`, `vbm_if_metal`). When
  `out_dir` is set, the VBM-aligned items are re-saved to the `.pt` cache so it
  matches what is returned.

## [0.9.7]

### Changed
- **Packaged fine-tuning head (`HeadsOnly_MACE.pth`) rebuilt for the V1.0
  backbone.** The API's default model was promoted to **V1.0**
  (`evMace_V1_MAE_Epoch_99`) on 2026-07-10, so the embeddings a default
  `tw_api_call` now returns are V1.0 embeddings. The head the package ships is the
  default for `subspace_projection`, and it must match the backbone that produced
  the embeddings. The previous head (extracted from V0.2) run against V1.0
  embeddings was badly wrong — **~38 eV** max eigenvalue error on bulk Sb. The new
  head, extracted from V1.0, reproduces the V1.0 Hamiltonian **exactly** (max
  |Δeig| = 0.0 meV through `subspace_projection`'s default path). Same architecture
  and parameter count (61,520) as before; only the trained weights changed.
- **If you fine-tune against embeddings from a specific older model**, pass that
  version to `tw_api_call(..., model="V0.2")` AND supply the matching head via
  `subspace_projection(..., heads_checkpoint=...)` — the packaged default now
  pairs with V1.0.

## [0.9.6]

### Changed
- **`Subspace_H_MSE_Loss` is now the matrix-element MAE from
  `TRAIN_MACE/MAE_TRAIN/ARR/train.py`, restricted to the energy window.**
  It returns the mean, over active matrix elements, of the *complex-magnitude*
  residual `|H_pred − H_target| = sqrt(dRe² + dIm² + 1e-12)` (one value per
  element), with the edge and onsite blocks pooled and equally weighted — the
  previous form was a squared error with a 10× edge weight and separate real/imag
  counting. The only difference from the training loss is the mask: only orbital
  pairs whose *both* orbitals lie in `[e_lo, e_hi]` contribute, so it scores the
  Hamiltonian error over exactly the blocks that shape the in-window bands.
  Verified to reproduce the training loss to machine precision (`|Δ| = 0`) when
  the window covers all orbitals. This term feeds the `"subspace"` loss of
  `subspace_projection` and `finetune_heads_multi` (as `h_mse_weight · H-term +
  eig_weight · eig`); because MAE has a different scale than the old MSE, revisit
  `h_mse_weight` if you were relying on its previous balance. The accurate-name
  alias **`Subspace_H_MAE_Loss`** is now exported (the legacy name still works).
- **`finetune_heads_multi` now defaults to equal loss weighting** —
  `h_mse_weight = 1.0`, `eig_weight = 1.0` (was `0.001` / `1.0`), so the
  matrix-element MAE and the eigenvalue loss contribute equally by default. Both
  remain adjustable via the same kwargs.

## [0.9.5]

### Fixed
- **`subspace_projection(hr_npz_path=...)` now actually downfolds the sector it
  exports (train == export).** The `.npz` path used to fit the *full* predicted
  H(k)'s in-window eigenvalues and then export a model built by *slicing out* the
  in-window orbitals — a model that was never trained. Because slicing discards
  the hybridization with the dropped orbitals, this produced a beautiful loss
  (self-distillation → ~1 meV) but badly wrong bands (up to ~1.7 eV off on the
  band path). The loss now trains the **downfolded** H(k) on exactly the orbitals
  that are exported, so what is fit is what is shipped. On a perovskite valence
  sector (window −8..0 eV) the exported bands go from RMS ~500 meV / worst
  ~1.7 eV to RMS ~190 meV / worst ~0.8 eV, and the reported eigenvalue loss now
  honestly reflects the exported model's accuracy.
- **The retained subspace is chosen by band character, not onsite energy.** A new
  band-weighted selector diagonalizes the target H(k) on the k-grid and keeps the
  orbitals carrying the most weight in the in-window bands (count = number of
  in-window bands = number of exported bands). Selecting by onsite window kept the
  right orbitals only when the sector is dominated by in-window-onsite orbitals
  (e.g. an O-2p valence sector); band weight is correct in general, including
  sectors that hybridize with orbitals whose site energy lies outside the window.
- `Eigenvalue_Only_Loss` gains optional `subspace_mapping` / `num_sub` arguments.
  With them it builds the downfolded H(k) (the projection path above); without
  them it keeps the previous full-H(k), closest-to-center matching for the
  bring-your-own-eigenvalues (DFT band) use case — fully backward compatible.
- **`model.to_pythtb()` no longer fails on left-handed cells** with PythTB's
  "Lattice vectors need to form right handed system." Many stored cells (e.g. the
  perovskite `.npz` bundles) are left-handed (`det(lattice) < 0`), which PythTB
  rejects outright. The converter now detects this and inverts all three lattice
  vectors (with the orbital positions and every hop `R`), yielding a right-handed
  cell with an identical band structure — time-reversal symmetry gives
  `E(k) = E(-k)`, so `solve_all`/`solve_one` bands are unchanged (verified equal
  to the source `H(k)` to ~1e-9 meV along a k-path). A warning notes the
  inversion; a genuinely zero-volume cell raises a clear error instead.

### Notes
- Residual error (~0.2 eV here) is the ceiling of a *static* minimal (18-orbital)
  model of an entangled sector; widen the window or accept a few extra bath bands
  for a tighter fit. The exported file is still `{embedding_stem}_pred.hdf5`
  (i.e. `embeddings_pred.hdf5` for the standard `project=True` bundle).

## [0.9.3]

### Added
- **Multi-material fine-tuning accepts the sparse `.npz` as a target Hamiltonian.**
  `prepare_finetune_target` now takes a `wannier90_hr.npz` path (or an in-memory
  `SparseHR`) in addition to `_hr.dat` / `.hdf5` / `tbmodels.Model`, densifying via
  `SparseHR.to_tbmodels()`. `prepare_finetune_targets_from_directory` globs
  `*_hr.npz` / `*.npz` (tried after `_hr.dat` / HDF5, so an explicit dense target
  still wins). The `.npz` target is bit-identical to the dense-HDF5 target
  (verified `max|Δ edge_targets| = 0`). `Tutorials/MultiMaterial_Finetune.ipynb`
  gains a self-contained npz appendix (builds a mini train/val set from the API,
  no external dataset) and its intro documents the npz target option.

## [0.9.2]

### Fixed
- **PyPI project links pointed at a nonexistent GitHub org** (`tailwater/tailwater`,
  a 404). Homepage/Issues now point at the real repo
  (`alextyner-tailwater/Tailwater`) and Documentation at the live manual,
  https://tailwater.readthedocs.io — which the README now also links prominently
  (plus PyPI/docs/license badges).
- **`Tutorials/Basics.ipynb` and `Tutorials/Surface_States.ipynb`** called
  `subspace_projection(..., graph_output_path=...)`, which no longer matches the
  `project=True` bundle (embeddings + sparse `.npz`) — running them against the
  current API raised a `KeyError`. Both now fine-tune from the `.npz`
  (`hr_npz_path`).
- **`SparseHR.to_tbmodels` (and hence `as_tbmodels` / `to_hdf5` / `to_hr_dat`)
  now carries the per-orbital positions through** instead of zeroing them, so a
  `tbmodels.Model` built from a sparse `.npz` is faithful to the one loaded from
  the dense HDF5 — including position-dependent quantities (e.g. WannierBerri
  Berry curvature). Eigenvalues/DOS/bands are unaffected (position-independent).

### Documentation
- **ReadTheDocs "Exporting models" page rewritten** to lead with the sparse
  `.npz` default: the `SparseHR` format, the format-detecting converters
  (`as_tbmodels`/`to_hdf5`/`to_hr_dat`/`to_pb`/`to_pythtb`/`to_kwant`, npz **or**
  hdf5 in), staying-sparse recipes (`Hk`/`eigsh_near_fermi`/`hr_dict`/`to_pb`/
  `to_kwant` from the COO), and why sparsity matters for large systems. Front-page
  + quickstart + installation + examples updated for the sparse default and npz
  fine-tuning; examples `01`/`02` refreshed.
- **Fine-tuning docs now lead with the sparse `.npz` (`hr_npz_path`)** — the
  `project=True` bundle returns `embeddings.pt` + `wannier90_hr.npz`, so
  `subspace_projection` is documented as fitting the heads to that Hamiltonian's
  in-window eigenvalues. `graph_output_path` is demoted to a one-line "advanced /
  dense-target" note (still functional in code for the `"subspace"`/`"full"`
  modes). Removed development-oriented wording from the fine-tuning docstrings
  (the "supplier's backbone is NEVER imported…" passage and the dense
  `edge_targets`-swapping "Bring-Your-Own-Targets" note) in favour of a concise
  customer-facing "bring your own targets" pointer (`make_eigenvalue_only_data`
  or your own SparseHR `.npz`). No code/behaviour change.

## [0.9.1]

### Documentation
- **README updated for the 0.9.0 sparse features** (no code change): documents
  `tw_api_call(output_format=...)`, a new **Sparse Hamiltonians (`SparseHR`) &
  format conversion** section covering `as_tbmodels` / `to_hr_dat` / `to_hdf5` /
  `to_pb` / `to_pythtb` / `to_kwant` (sparse `.npz` → tbmodels / Wannier90
  `_hr.dat` / pybinding / PythTB / Kwant), the `subspace_projection(hr_npz_path=…)`
  fine-tune-from-`.npz` path, and the corresponding API-reference entries.

## [0.9.0]

### Added
- **Sparse Hamiltonian support (`SparseHR`)** — the optimized inference backend
  can now return the Hamiltonian as a sparse `wannier90_hr.npz` (COO hops +
  on-site + optional geometry), which is O(N) in RAM/egress instead of O(N²) and
  is what makes large systems tractable. `tailwater.SparseHR` loads that `.npz`
  and exposes `Hk`, `eigvals_grid`, `eigsh_near_fermi`, `hr_dict`, and the
  converters `to_tbmodels` / `to_hdf5` / `to_hr_dat` / `to_pb` / `to_kwant`
  (pybinding / Kwant are built straight from the COO, so they never densify).
- **Format-detecting converters** — top-level `to_pb`, `to_pythtb`, `to_kwant`,
  `to_hr_dat`, `to_hdf5`, `as_tbmodels` that auto-detect the input
  (`SparseHR` / `.npz`, or `tbmodels.Model` / `.hdf5` / `_hr.dat`) and dispatch,
  so the same call works regardless of format:
  `to_hr_dat("wannier90_hr.npz", "wannier90_hr.dat")`.

### Changed
- **`tw_api_call` gains `output_format` (`"auto"` | `"sparse"` | `"hdf5"`,
  default `"auto"`)** and requests the sparse `.npz` from the server. Behaviour:
  small systems (`< 30` atoms) are auto-converted to `wannier90_hr.hdf5`
  client-side and returned under `"hdf5"` exactly as before (the `.npz` is kept
  too, under `"npz"`); large systems stay sparse (returned under `"npz"`) with a
  printed note on how to convert / analyse them. A server that predates the
  sparse backend ignores `?format=` and returns HDF5, so `"auto"` degrades
  cleanly — no client break.
- **`subspace_projection` accepts `hr_npz_path=`** as an alternative to
  `graph_output_path`, so `project=True` works from just `embeddings.pt` + the
  sparse `.npz`: the `.npz` Hamiltonian's in-window eigenvalues drive the
  eigenvalue-only downfolding loss. `graph_output_path` is now optional (provide
  exactly one of the two).
- **Bolder default band lines.** `BandStructure` / `bulk_band_structure` default
  to `linewidth=1.6` (bands and the solid E_F line), matching the WannierTools
  gnuplot bulkek convention (`w lp lw 2`). Tunable via `linewidth=`.

## [0.8.0]

### Changed
- **Packaged `HeadsOnly_MACE.pth` rebuilt from the V0.2 backbone**
  (`evMace_MAE_Epoch_52`). The production API default model is now V0.2, so
  the embeddings it returns come from the V0.2 backbone; the bundled
  fine-tune starting heads are regenerated from the same checkpoint so
  `subspace_projection` / `finetune_heads_multi` see head weights that match
  those embeddings. (Customers who request embeddings with `?model=V0.0` /
  `?model=V0.1` should pair them with the matching heads.)

## [0.7.0]

### Changed
- **`symmetrize` now defaults to `False` on `tw_api_call`** (was `True` in
  0.5.0–0.6.0). A plain call returns the raw prediction again; pass
  `symmetrize=True` to route to the Kramers-fixed endpoint. This is a
  client-side routing default only — the server endpoints are unchanged.

## [0.6.0]

### Added
- **`surface_charge_density`** — real-space surface charge-density heat maps of
  a general `(hkl)` slab, built directly from a Wannier Hamiltonian's `H(R)`.
  Accepts any model form: a `tbmodels.Model`, a tbmodels HDF5 path, a DFT
  Wannier90 `*_hr.dat`, or the dict from the new `load_hr`. Renders a top view
  (down the surface normal) + a side cross-section; `energy_window=` restricts
  to near-`E_F` states to image topological surface states. Also exports
  `load_hr` and `supercell_self_check` (verifies the general-`(hkl)` integer
  supercell remap reproduces the bulk spectrum to machine precision).
- **`examples/11_surface_charge_density.py`** + docs page
  (`docs/api/surface_charge.rst`).

## [0.5.1]

### Added
- **`symmetrize_targets` on `Subspace_EigLoss` / `subspace_projection`** —
  pair-averages the target eigenvalues so the fit enforces Kramers degeneracy,
  gated on detected `P` / `C2z` symmetry (off for non-PT crystals).

## [0.5.0]

### Changed
- **`symmetrize=True` is now the default on `tw_api_call`** — the standard call
  returns a Kramers-fixed `wannier90_hr.hdf5` when the crystal has `P` / `C2z`,
  else the raw model with an explanatory note. The `return_*` flags take
  precedence over `symmetrize`.

### Added
- **`model` parameter on `tw_api_call`** (`"V0.0"` / `"V0.1"`, default = server
  default) to select the inference checkpoint.

## [0.4.18]

### Added
- **`dev` flag on `tw_api_call`** — pass `dev=True` to opt into the server's
  canonical-cell position-wrap fix for band structures (sent as a `?dev=true`
  query param). Corrects bands for structures whose atoms sit on/over the
  unit-cell boundary (e.g. CIF fractional coords numerically ~1.0), which
  previously made the finite neighbor-shell sample the wrong periodic images.
  Default `False` reproduces prior behavior; older servers ignore the flag.

## [0.4.17]

### Added
- **Three-way band-structure comparison in
  `examples/10_multi_material_finetune.py`** — replaces the
  fine-tuned-only plot from 0.4.16. After training, the example now
  computes and overlays bands for three models on a single figure:

  1. **target** (black, solid) — the user's own ``_hr.dat`` /
     ``_hr.hdf5`` loaded via ``tbmodels.Model.from_wannier_files``,
     then Fermi-shifted to ``E_F = 0`` via ``align_to_vbm`` using the
     value parsed by ``parse_win_fermi_energy``. This is the same
     reference the multi-finetune loss saw during training.
  2. **pre-tune** (blue, dashed) — the packaged ``HeadsOnly_MACE.pth``
     run on the same validation embedding *without* any fine-tuning.
     The "before" picture.
  3. **post-tune** (red, solid) — the ``HeadsFT_multi_best.pth``
     produced by ``finetune_heads_multi`` run on the same embedding.
     The "after" picture.

  All three are computed on a generic Γ → M → K → Γ path inside one
  ``threadpoolctl.threadpool_limits(1)`` context, then plotted on a
  single matplotlib axis with distinct line styles. Watching the
  pre-tune blue dashes shift visibly toward the black target as
  training progresses is the cleanest single-figure way to validate
  that the multi-material fine-tune is actually doing something
  useful on the held-out material.

  Saved as ``{val_subdir}/{name}_bands_comparison.png`` alongside the
  predicted hr-model from the post-finetune run.


## [0.4.16]

### Added
- **End-to-end "use the fine-tuned heads" section in
  `examples/10_multi_material_finetune.py`** — after training, the
  script now:

  1. Reloads the best-val (or final) `HeadsFT_multi_*.pth` checkpoint
     via `load_heads_only_checkpoint`.
  2. Runs the heads on the first validation material's API embedding.
  3. Assembles the resulting `(edge_pred, onsite_pred)` into a
     `tbmodels.Model` via `build_hr_model_fast` and writes it as
     `{val_subdir}/{name}_finetuned_hr.hdf5`.
  4. Plots the bulk band structure on a generic Γ → M → K → Γ path
     and writes it as `{val_subdir}/{name}_bands_finetuned.png`.

  Also exposes the inference recipe for a brand-new structure (with
  a fresh `tw_api_call(..., return_embeddings=True)`) as a reference
  function at the bottom of the script.

### Fixed
- **macOS conda libomp clash** that segfaulted the example mid
  band-plot (PyTorch's bundled libomp and the libomp used by
  numpy / matplotlib racing in the same process). The example now
  sets `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"` *before* any
  torch import and wraps `bulk_band_structure` in
  `threadpoolctl.threadpool_limits(1)` to pin BLAS to a single
  thread for the duration. Together these two guards keep the
  in-process pipeline clean; the example exits 0 cleanly on a
  vanilla macOS conda environment without any shell env-var
  preamble. Linux users are unaffected — the guards no-op on
  systems without the conflict.


## [0.4.15]

### Fixed
- **`prepare_finetune_targets_from_directory` now prefers
  `wannier90.win` over `input.win`** when both are present in the
  same subdirectory.

  Background: the API's embedding endpoint writes its canonical
  Wannier90 input as `input.win` alongside the embedding `.pt`, while
  the user's own Wannier90 input — the one used to generate the
  fine-tune hr-file — is typically named `wannier90.win`. The 0.4.14
  walker globbed `*.win` and picked alphabetically, so it grabbed
  `input.win` (the API's full-projection .win) instead of the user's
  restricted-projection `wannier90.win`. Two failure modes followed:

  1. `tbmodels.Model.from_wannier_files` was called with the wrong
     .win, leading to all-zero Wannier-centre positions when the
     API's 8-atom .win didn't agree with the user's 6-atom hr.
  2. The hr-topology fallback added in 0.4.14 then saw all 44
     compact orbitals at one position and emitted
     `Atom block of size 44 cannot be mapped to a standard Wannier
     shell combination`, even though everything *could* have worked
     if the right .win had been picked up front.

  The fix flips the default `win_patterns` to
  ``("wannier90.win", "*.win")`` — exact `wannier90.win` first, any
  `.win` as fallback. Customers with a custom-named target .win can
  still override via `win_patterns=("my_target.win", "*.win")`.

  Verified on three layouts:

  - both `wannier90.win` + `input.win` → picks `wannier90.win` ✓
  - only `input.win`                    → picks `input.win` ✓
  - only `wannier90.win`                → picks `wannier90.win` ✓


## [0.4.14]

### Fixed
- **`prepare_finetune_target` now auto-recovers when the
  directory's `.win` projection block doesn't match the hr-file's
  actual orbital count** — the typical "fine-tune on materials with
  restricted projections" case. Previously, customers with hr-files
  Wannierized using just a subset of the canonical 18-orbital basis
  (e.g. `W: d` and `Se: p` → 10 + 6 = 16 compact orbs per WSe₂
  formula unit) hit a `ValueError: Orbital-map size (108) does not
  match hr_model.size (44)` because the API-style `.win` next to
  the hr still listed full `s, p, d` projections for the embedding
  step.

  The loader now falls back to the new
  `infer_active_orbitals_from_hr` helper whenever the .win-implied
  orbital count disagrees with `hr_model.size`. The fallback walks
  the hr-file's per-orbital `model.pos` groupings, counts compact
  orbitals per atom, and maps to the canonical Wannier shell
  combination (2 = s, 6 = p, 10 = d, 8 = s+p, 12 = s+d, 16 = p+d,
  18 = s+p+d). For physically reasonable projections the mapping is
  unambiguous, so the inferred per-atom shell list matches what
  `CleanedDatasets.ipynb` derives from a matching .win.

  Both paths produce the same `gdata.edge_targets` for materials
  where the .win and hr-file agree, so the change is backward
  compatible. A one-line log message reports which path was taken
  per material:

      [prepare_finetune_target] [WSe2-mock] .win projection implies 124
        compact orbitals but the hr-file has 44. Falling back to per-atom
        shell inference from the hr-file's position groupings — typical
        when the directory's .win is the API-side full-projection file
        but the hr was Wannierized with a restricted projection.

### Added
- **`tailwater.infer_active_orbitals_from_hr(hr_model, *, pos_tol=1e-6)`**
  — public helper that returns the canonical per-atom spatial-orbital
  list derived from the hr-file's own structure. Useful when the
  user wants the orbital layout but does not have (or trust) a
  matching .win projection block. Raises a clear `ValueError` if any
  per-atom compact count doesn't match a standard Wannier shell
  combination, so non-standard projections surface early instead of
  silently miscoding the targets.


## [0.4.13]

### Fixed
- **`prepare_finetune_target` could not load Wannier90 `_hr.dat`
  files** — the loader called `tbmodels.Model.from_hr_file(...)`,
  which is not part of the tbmodels public API. The directory walker
  surfaced this as a per-material `[skip]` line that read
  `AttributeError: type object 'Model' has no attribute 'from_hr_file'`
  on every subdirectory that had a `.dat` instead of an `.hdf5`,
  even when the rest of the inputs were correct.

  The correct API is `tbmodels.Model.from_wannier_files(hr_file=...)`
  — the loader now calls that. When the matching `.win` is also
  available in the same directory, it's passed through as
  `win_file=win_path, pos_kind='nearest_atom'` so orbital positions
  get assigned from the .win's `atoms_cart` block rather than
  requiring an extra `*_centres.xyz`.

  Verified end-to-end with the user's exact failing layout — a
  subdirectory named `s_-0.04_-0.25` containing `embeddings.pt`,
  `wannier90.win`, and `wannier90_hr.dat`:

      [ok]   s_-0.04_-0.25: 1088 edges, 124 active orbitals
             (embed=embeddings.pt, win=wannier90.win, hr=wannier90_hr.dat)
      Prepared 1 materials.


## [0.4.12]

### Added
- **`prepare_finetune_targets_from_directory(..., generate_embedding=True,
  user=..., password=...)`** — the directory walker can now call the
  API to generate any missing embedding file itself, so the user only
  needs to drop the (`.win`, `_hr.dat`) pair into each subdirectory:

      datasets/train/
      ├── Bi2Se3/
      │   ├── wannier90.win        # required
      │   └── wannier90_hr.dat     # required
      ├── Bi2Te3/
      │   └── ...
      └── ...

  Per subdirectory, the function reconstructs the Structure from the
  .win itself (via the new :func:`structure_from_win`) and calls
  :func:`tw_api_call` with ``return_embeddings=True`` to populate
  `{subdir}/embeddings.pt`. Subdirectories that already have an
  embedding are skipped — re-runs don't burn extra credits unless
  `force_regenerate=True` is passed.

  New related public helpers:

  - `parse_win_lattice(win_path) -> np.ndarray` — the 3×3 lattice
    matrix from the ``unit_cell_cart`` block (Bohr → Å conversion
    handled).
  - `structure_from_win(win_path) -> pymatgen.Structure` — combines
    `parse_win_atoms` + `parse_win_lattice` into a Structure ready to
    hand back to `tw_api_call`.

  Lazy import: the API-call code path only fires when
  `generate_embedding=True`, so users who only need the discovery
  loop don't need API credentials in scope.

### Fixed
- **`parse_win_fermi_energy` now warns + returns `None`** instead of
  raising when it finds a templated `fermi_energy = efermi`
  placeholder. The previous strict behavior made
  `prepare_finetune_targets_from_directory` skip whole materials
  whose .win still carried the placeholder string from
  `gen_struct` / Wannier90 template generation, even when they
  otherwise had everything needed for fine-tuning. The new behavior
  treats an unparseable value as "no shift requested" with a
  visible `RuntimeWarning`.


## [0.4.11]

### Changed
- **`prepare_finetune_target` and
  `prepare_finetune_targets_from_directory` now auto-read the
  Fermi energy from each material's .win file and shift its on-site
  energies so `E_F = 0`** — matching the convention used to build
  the training data in `CleanedDataset.ipynb`. The Tailwater model
  is trained on `E_F = 0`-referenced Hamiltonians, so user fine-tune
  targets need to follow the same convention; without the shift the
  loss is dominated by the constant Fermi offset rather than the
  band-structure detail the user actually wants to refine.

  Per-material, the `fermi_energy` keyword in the .win file
  (whatever its sign) is subtracted from every on-site diagonal
  entry before the target tensor is built. The cost is zero — it's a
  single subtraction on the already-walked entries of
  `hop[(0,0,0)]`. Both functions print one line per material noting
  the value that got picked up:

      [prepare_finetune_target] [Bi2Se3] using fermi_energy = -0.432100 eV
        from wannier90.win (subtracted from on-sites to set E_F = 0)

  Override semantics:

  - `fermi_shift=None` (default) → read `fermi_energy` from each .win.
  - `fermi_shift=0.0`            → disable shifting entirely.
  - `fermi_shift=<float>`        → apply that shift to every material,
                                    ignoring the .win values.

### Added
- **`tailwater.parse_win_fermi_energy(win_path)`** — public parser
  that returns the .win's `fermi_energy` (eV) or `None` if absent.
  Handles all three Wannier90 separator conventions
  (`fermi_energy = X`, `fermi_energy : X`, `fermi_energy  X`),
  ignores comments, skips lines inside explicit `begin … end` blocks.


## [0.4.10]

### Added
- **`tailwater.prepare_finetune_targets_from_directory(root_dir,
  ...)`** — bulk auto-discovery of (embedding, hr, .win) triples
  from a tree of per-material subdirectories.

  Layout convention:

      datasets/train/
      ├── Bi2Se3/
      │   ├── embeddings.pt
      │   ├── wannier90.win
      │   └── wannier90_hr.dat
      ├── Bi2Te3/
      │   └── ...
      └── ...

  One subdirectory per material; the **subdirectory name becomes the
  material name** in training logs and the cached `.pt` filename. The
  function walks the tree, finds each triple via glob patterns
  (defaults: `*embeddings*.pt`, `*.win`, `*_hr.dat` / `*_hr.hdf5`),
  and calls `prepare_finetune_target` once per discovered
  subdirectory. Returns the list of prepared items ready to hand to
  `finetune_heads_multi`.

  Quick recipe:

  ```python
  from tailwater import (
      prepare_finetune_targets_from_directory,
      finetune_heads_multi,
  )
  train_items = prepare_finetune_targets_from_directory("datasets/train",
                                                         out_dir="cache")
  val_items   = prepare_finetune_targets_from_directory("datasets/val",
                                                         out_dir="cache")
  finetune_heads_multi(train_targets=train_items, val_targets=val_items,
                       start_lr=5e-5, end_lr=5e-7, num_epochs=50,
                       energy_range=(-2.0, 2.0), decay_sigma=1.0,
                       device="cuda", save_path="finetune_out")
  ```

  Subdirectories missing any of the three required files are skipped
  with a warning by default; pass `strict=True` to make missing files
  raise instead. Glob patterns are user-customisable for non-standard
  filename conventions.

  Verified end-to-end on a synthetic 3-subdirectory tree (2 complete +
  1 missing .win): the discovery skips the bad one with a warning,
  the full multi-finetune loop runs to completion, and `strict=True`
  raises with a clear "missing .win" message on the same input.


## [0.4.9]

### Changed
- **`prepare_finetune_target` now accepts a `.win` file directly** —
  the per-atom active-orbital layout is parsed straight out of the
  Wannier90 projection + atoms_cart blocks, using the same
  convention as the API's server-side `process_win`. Customers no
  longer need to type per-atom orbital lists by hand:

  ```python
  item = prepare_finetune_target(
      embed_path        = "outputs/Bi2Se3_embeddings.pt",
      hr_path_or_model  = "wannier_data/Bi2Se3_hr.dat",
      win_path          = "wannier_data/Bi2Se3.win",
      name              = "Bi2Se3",
  )
  ```

  `active_orbitals` remains available as an explicit override for the
  rare case where the fine-tune should run on a subspace smaller than
  the full Wannier projection. The signature change is backward
  compatible — `active_orbitals` is still keyword-accessible — but
  is no longer required.

### Added
- **`tailwater.active_orbitals_from_win(win_path)`** — public helper
  that returns the per-atom spatial-orbital list a .win file implies.
  Output matches the API server-side convention so customers can use
  the same layout the API saw at embedding time.
- **`tailwater.parse_win_projections(win_path)`** and
  **`tailwater.parse_win_atoms(win_path)`** — lower-level parsers for
  the projection and atoms_cart blocks. Useful for sanity-checking
  that the .win the user is fine-tuning against matches the structure
  they uploaded to the API.

Verified: the parsed active mask matches the active mask stored in
the API embedding to the bit for the test material (KInTe), and the
4-epoch CPU smoke run produces an identical training trajectory to
the explicit-list variant.


## [0.4.8]

### Added
- **Multi-material heads fine-tune against user-supplied Wannier
  targets** — complementing single-material `subspace_projection`,
  which uses the API's own full-model output as a self-distillation
  target. The new path lets users refine the heads on a set of N
  materials whose ground-truth Hamiltonians they computed
  themselves.

  Three new public symbols (`from tailwater import ...`):

  - `prepare_finetune_target(embed_path, hr_path_or_model,
    active_orbitals, *, fermi_shift=0.0, out_path=None, name=None)`
    Merges an API embedding `.pt` with a user-supplied `tbmodels.Model`
    (or hr-file path), producing a per-material training item whose
    `gdata.edge_targets` is filled from the user's Hamiltonian and
    whose `gdata.node_features[:, 109:127]` carries the user's
    active-orbital mask. Critically, the user's hr need NOT have the
    full 18 spatial orbitals per atom — each atom can carry an
    arbitrary subset of `{s, pz, px, py, dz2, dxz, dyz, dx2-y2, dxy}`.
    The (0,0,0)-block doubling convention is handled transparently
    so the on-site values in `gdata.edge_targets` are physical.

  - `finetune_heads_multi(train_targets, *, start_lr, end_lr,
    num_epochs, energy_range, decay_sigma, device, save_path,
    val_targets=None, val_every=5, loss_mode="subspace",
    heads_checkpoint=None, h_mse_weight=0.001, eig_weight=1.0,
    kgrid_n=4, grad_clip=1.0)`
    Cosine-annealed AdamW over the N training materials per epoch
    (full-batch gradient accumulation across materials). Subspace
    eigenvalue loss masked outside `energy_range` per material;
    optional validation set with mean validation eigenvalue loss
    reported every `val_every` epochs; best-val checkpoint kept
    alongside the final one. Saves to
    `HeadsFT_multi_final.pth` / `HeadsFT_multi_best.pth`.

  - `build_active_mask`, `build_edge_targets_from_hr`,
    `SPATIAL_LABEL_TO_INDEX` — lower-level building blocks for users
    who want to bypass `prepare_finetune_target` and stitch their
    own per-material items together.

  See `examples/10_multi_material_finetune.py` for the canonical
  recipe.


## [0.4.7]

### Added
- **`tailwater.wb_system_with_spin(model, ...)`** — builds a
  `wannierberri.system.System_R` with spin matrix elements (`SS_R`)
  populated, enabling spin-resolved calculators (most importantly
  `wannierberri.calculators.static.SHC`) that WannierBerri's own
  `System_R.from_tbmodels(spin=True)` doesn't support out of the box.
  The function exploits the fact that every Wannier function in the
  Tailwater 18-orbital basis is an exact σ_z eigenstate with the
  convention `orbital_index = spatial_index * 2 + spin_index` to
  construct `SS_R[(0,0,0)]` analytically from Pauli matrices.

  Three modes for resolving the σ_z eigenstate doublets, in order of
  priority:

  1. Caller passes `pairs=[(up_idx, down_idx), ...]` explicitly.
  2. Caller passes `basis_json_path=...` (the JSON written by
     `subspace_projection`).
  3. **(default)** Inferred from the model's atomic-position topology
     via the new `spin_pairs_from_model_topology(model)` helper:
     orbitals at the same lattice position are grouped per atom, then
     paired as consecutive Kramers partners, with an on-site-energy
     match check.

  Example: end-to-end intrinsic spin Hall conductivity on Bi₂Se₃
  lands in ~13 s on a laptop and shows the expected in-gap plateau
  of σ^z_xy ≈ -285 (ℏ/e)·S/cm (canonical SHC topological signature):

  ```python
  import numpy as np, wannierberri as wb
  from tailwater import tb_model, wb_system_with_spin

  model = tb_model.load("wannier90_hr.hdf5")
  sys   = wb_system_with_spin(model)

  Efermi = np.linspace(-2.0, 2.0, 41)
  grid   = wb.Grid(sys, NK=(8, 8, 8), NKFFT=(4, 4, 4))
  result = wb.run(sys, grid=grid, calculators={
      "shc": wb.calculators.static.SHC(
          Efermi=Efermi,
          kwargs_formula={"spin_current_type": "simple"},
      ),
  }, parallel=False, symmetrize=False, dump_results=False)
  ```

  See `examples/07_spin_hall_conductivity.py` for a full sweep with
  the DOS panel for context.


## [0.4.6]

### Fixed
- **`subspace_projection(device='cuda', ...)` crashed at the hr-write
  step** with a cross-device error like
  ``RuntimeError: expected device cuda:0 but got device cpu`` (the
  exact message varies by torch version). The `build_hr_model` /
  `build_hr_model_fast` builders allocate the dense intermediate
  `HoppT` tensor on CPU, then fancy-index-assign from `edge_pred` /
  `onsite_pred`. When the surrounding workflow runs on CUDA those
  inputs are GPU-resident and the assignment errors. The builders now
  detach + move every torch-tensor input to CPU at the boundary, so
  callers can pass GPU tensors without the build step caring.

  Verified end-to-end on the equivalent macOS `mps` device (the only
  non-CPU device available on the build host): the resulting
  `tbmodels.Model` produces a Hamiltonian bit-identical to the CPU
  path (max diff = 0 at every k).


## [0.4.5]

### Added
- **`model.to_kwant()`** — instance-bound converter from the loaded
  `tbmodels.Model` into a `kwant.Builder` with a 3D
  `kwant.TranslationalSymmetry`. Parallel in spirit to
  `model.to_pb()` and `model.to_pythtb()`. After wrapping the
  returned Builder via `kwant.wraparound.wraparound(...).finalized()`
  and sampling H(k), the eigenvalues match `model.hamilton(k_frac)`
  to **float64 precision** (~1e-13 eV) at every k.

  Quick usage:

  ```python
  import numpy as np, kwant
  from tailwater import tb_model

  model = tb_model.load("wannier90_hr.hdf5")
  syst  = kwant.wraparound.wraparound(model.to_kwant()).finalized()

  # Kwant's wraparound k-parameters are 2π·k_frac (per-cell Bloch
  # phase), NOT Cartesian rad/length like pybinding's.
  phase = 2 * np.pi * np.array([0.5, 0.0, 0.0])
  H = syst.hamiltonian_submatrix(
      params=dict(k_x=phase[0], k_y=phase[1], k_z=phase[2]),
  )
  ```

  The returned Builder is *unfinalised* so it can also serve as the
  base for transport calculations (attach leads + call
  `kwant.smatrix` / `kwant.greens_function`).

  Requires `conda install -c conda-forge kwant` (kept out of
  tailwater's deps; a clear ImportError points at the install command
  if the user calls `.to_kwant()` without it).


## [0.4.4]

### Added
- **`model.to_pythtb()`** — instance-bound converter from the loaded
  `tbmodels.Model` into a `pythtb.tb_model`, parallel in spirit to
  `model.to_pb()`. After conversion,
  `py_model.solve_one(k_frac)` and
  `np.linalg.eigvalsh(model.hamilton(k_frac))` match to **float64
  precision** (~5e-14 eV) at every k. Unlike the pybinding path,
  PythTB uses fractional k and fractional orbital positions directly,
  so no companion `k_cart_from_frac` is needed — the same recipe
  that worked with `tbmodels.Model.hamilton(k)` works with the
  PythTB model.

  Quick usage:

  ```python
  from tailwater import tb_model
  model    = tb_model.load("wannier90_hr.hdf5")
  py_model = model.to_pythtb()
  eig      = py_model.solve_one([0.0, 0.0, 0.0])     # Γ
  py_slab  = py_model.cut_piece(num=6, fin_dir=2)    # 6-layer slab
  ```

  Requires `pip install pythtb` (kept out of tailwater's dependency
  set; a clear ImportError points at the install command if the user
  calls `.to_pythtb()` without it).


## [0.4.3]

### Fixed
- **`model.to_pb()` now produces a pybinding lattice whose H(k) eigenvalues
  match `model.hamilton(k)` to float32 precision** (~1e-6 eV) at every k.
  Two bugs were behind the previously-observed band-structure discrepancy:

  1. **On-site doubling.** tbmodels' `hamilton()` constructs H(k) via
     ``Σ_R stored[R] e^{ikR}`` followed by ``H += H.c.``. The H.c. step
     supplies the missing -R half for R ≠ 0, but at R=(0,0,0) it
     doubles the stored block on top of itself — so tbmodels' internal
     `hop[(0,0,0)]` is exactly **half** the physical on-site block.
     `to_pb` previously fed the half-stored block to pybinding,
     producing a Hamiltonian missing half of every on-site
     contribution. Now multiplies `hop[(0,0,0)]` by 2 before feeding
     pybinding.

  2. **Position basis.** Pybinding's `add_one_sublattice` expects
     positions in Cartesian (length units); `tbmodels.Model.pos` stores
     them in fractional (lattice) coordinates. `to_pb` previously
     passed the fractional values through unchanged. Eigenvalues were
     invariant under this (just a per-orbital unitary phase) but
     pybinding's real-space geometry routines and Brillouin-zone
     calculations were wrong. Now converts with `pos_cart = pos_frac @ LM`.

### Added
- **`tailwater.k_cart_from_frac(k_frac, lattice_vectors)`** — converts
  a fractional k-point (or batch) to pybinding's Cartesian (rad/length)
  convention via ``k_cart = 2π · inv(LM) @ k_frac``. Pair with
  `pb.Model.set_wave_vector(...)` to sample bands on the pybinding side
  at the same k as `model.hamilton(k_frac)` on the tbmodels side.

If you used `model.to_pb()` in 0.4.0–0.4.2 and observed band-structure
discrepancies vs. `model.hamilton(k)`, **upgrade to 0.4.3** — no API
changes, just correct numbers.


## [0.4.2]

### Performance
- **`SurfaceGreensFunction` and `FermiArcMap` are now 3–6× faster** in their
  default configurations and 8–12× faster with multi-process parallelism on
  a typical 16-core CPU. Two new knobs control the speed/memory trade-off:

  * **Batched Lopez-Sancho recursion** (always on). For each k-point the
    recursion is now run as a single batched LAPACK pass over all energies
    (or chunks of size ``chunk_size``, default ``256``) rather than one
    serial solve per energy. The two `solve` calls per Lopez-Sancho step
    that share the same coefficient matrix are also combined into a single
    multi-RHS solve, halving the LU factorization work.
  * **k-point parallelism** via the new ``n_jobs`` kwarg (default ``1`` —
    no behavior change). Pass ``n_jobs=-1`` (all cores) or any integer to
    fan k-points out across worker processes through ``joblib``. Each
    worker pins itself to one BLAS thread to avoid oversubscription, so
    scaling is close to linear in the number of physical cores until
    pickling overhead bites (typically at ~16 workers for this problem).

    Recommended recipe for any nontrivial run::

        SurfaceGreensFunction(model, ..., n_jobs=-1)
        FermiArcMap(model, ..., n_jobs=-1)

  All results are bit-exact relative to the previous serial implementation
  (verified against a Bi₂Se₃ slab: max `|Δspectral density|` = 0.0).

### Added
- ``joblib >= 1.0`` as a runtime dependency (used only when ``n_jobs != 1``;
  ``joblib`` is also a transitive dependency of ``scipy`` and ``sklearn``,
  so it's almost always already installed).


## [0.4.1]

### Fixed
- **`SurfaceGreensFunction.run()` and `FermiArcMap.run()`** — both crashed with
  `AttributeError: 'Model' object has no attribute '_gen_ham'` on every
  `tbmodels` ≥ 1.4 install. `_gen_ham` was a private helper in an older
  internal fork; the public, supported API is `Model.hamilton(k)`. Both
  call sites now use `hamilton(k)`, so surface-state and Fermi-arc
  calculations work again out of the box.

If you installed `0.4.0`, upgrade with `pip install -U tailwater` — every
other 0.4.0 feature (VBM alignment, bundled HeadsOnly checkpoint, default
production API URL) is preserved.


## [0.4.0]

### Added
- **`compute_band_edges(model, k_mesh=(4,4,4))`** — locates VBM / CBM / gap
  on a uniform Monkhorst-Pack k-mesh by taking `VBM = max(eigs < 0)` and
  `CBM = min(eigs > 0)` from the model's spectrum (assuming the training
  convention `E_F = 0`). Returns `{"vbm","cbm","gap","is_metal"}`.
- **`align_to_vbm(model, k_mesh=(4,4,4), fermi_level=None, if_metal="warn")`**
  — returns a deep copy of the model with on-site energies shifted by
  `-VBM`, so the valence band maximum sits at zero. This is the natural
  reference for band-edge plots / DOS / surface-state calculations on
  semiconductors and insulators. Pass `fermi_level=<float>` to override
  the auto-detected VBM with a known value. For metals (no clean gap
  around E=0), the default `if_metal="warn"` emits a `RuntimeWarning`
  and returns the unshifted model so downstream code still runs;
  `"raise"` and `"skip"` are also accepted.

Recommended workflow on a non-metal:
```python
from tailwater import tb_model, align_to_vbm, BulkDOS

model = tb_model.load("wannier90_hr.hdf5")
model = align_to_vbm(model)             # VBM is now at E=0 across all calculators
dos   = BulkDOS(model, energies=(-3, 3), k_mesh=(8,8,8)).run()
```


## [0.3.2]

### Changed
- **Dropped the `[pybinding]` extra.** Customers no longer need the awkward
  bracket-syntax install. The recommended pattern is:

      pip install tailwater                # base install
      pip install pybinding-dev            # only if you call subspace_projection or tb_model.to_pb()

  `pybinding-dev` is a regular PyPI package, installed the same way it would
  be on its own. The `ImportError` raised by `build_hr_model` /
  `build_hr_model_fast` now points at `pip install pybinding-dev` directly.


## [0.3.1]

### Fixed
- **Bundled `HeadsOnly_MACE.pth` now matches the production backbone.**
  The 0.3.0 ship was built from an older `WanE3MACE.irreps_mid` (dim 820) and
  raised `RuntimeError: Embedding dim 851 != heads' irreps_in.dim 820` when
  fed real embeddings from the production API. Regenerated the heads from
  the production `evMace_Epoch_51.pth` checkpoint against the current
  `WanE3MACE` (`irreps_mid = 64x0e+64x0o+32x1o+16x1e+12x2o+25x2e+18x3o+9x3e+
  4x4o+9x4e+4x5o+4x5e`, dim 851) so the heads' `irreps_in` lines up with
  the embeddings the API returns. No code changes — just the bundled
  checkpoint.


## [0.3.0]

### Added
- **Bundled MACE-compatible HeadsOnly checkpoint.** `HeadsOnly_MACE.pth`
  (~1.9 MB, built from the production `WanE3MACE` backbone via
  `API/make_heads_only.py`) now ships *inside* the installed package via
  `[tool.setuptools.package-data]`. `subspace_projection(...)` defaults to
  loading it automatically, so customers don't have to source a HeadsOnly
  checkpoint themselves.

### Fixed
- **`subspace_projection` was defaulting to a Lite-era heads checkpoint.**
  Previously `heads_checkpoint: str = "HeadsOnly.pth"` looked for a file in
  the caller's CWD that (a) usually didn't exist, or (b) if it did, was the
  retired `WanE3Lite`-backbone checkpoint that's incompatible with the
  embeddings the API now returns from `WanE3MACE` — leading to silently
  wrong fine-tuned heads. The default is now `None` and resolves at
  call time to the bundled `HeadsOnly_MACE.pth`. Pass an explicit
  `heads_checkpoint=` only if you're starting from a custom checkpoint.


## [0.2.2]

### Fixed
- **`pip install tailwater` (no extras) is now importable.** Previous releases
  put `import pybinding as pb` at the top of `tailwater.hr_export`, so just
  `import tailwater` raised `ModuleNotFoundError: No module named 'pybinding'`
  for any user who hadn't installed the `[pybinding]` extra. The import is
  now lazy: `import tailwater` succeeds with no extras, and a clear
  `ImportError` (with the install hint) fires only when `build_hr_model` or
  `build_hr_model_fast` is actually called without `pybinding` installed.

  If you call those builders, install pybinding directly:

      pip install pybinding-dev

  Most users don't need it — they upload structures and consume the returned
  HDF5 through `tb_model.load(...)`.


## [0.2.1]

### Docs
- Removed every customer-facing reference to non-default API endpoints
  from `README.md`, `docs/installation.rst`, `docs/quickstart.rst`, and the
  `tw_api_call` docstring / `DEFAULT_API_URL` comment in `tailwater.client`.
  The default endpoint (`https://api.tailwater.io`) is what every normal
  user should hit, and the docs no longer suggest otherwise.

### Unchanged (still supported, just not advertised)
- The `api_url=` keyword argument on `tw_api_call(...)` and
  `remaining_credits(...)`.
- The `TW_API_URL` environment variable.

Both remain functional for the rare case the Tailwater team points a user
at a non-default endpoint; they're simply not surfaced in the user docs.


## [0.2.0]

### Changed
- **Default API endpoint is now the hosted Tailwater inference API**
  (`https://api.tailwater.io`). The client talks to it automatically — no
  configuration needed beyond your credentials. The `api_url=` argument and
  `TW_API_URL` environment variable remain available for the rare case the
  Tailwater team points you at a non-default endpoint.

### Removed
- Stale `TW_API` legacy-callable reference dropped from `README.md` and
  `docs/api/client.rst` (the symbol itself was removed in an earlier change,
  but the doc references lingered and produced Sphinx warnings).

### Docs
- Added an "API access" section to `README.md` and a "Getting API access"
  section to `docs/installation.rst` covering the default endpoint,
  credentials flow (HTTP Basic, request from the Tailwater team), credit
  metering, and how to check the balance.
- `docs/quickstart.rst` opens with a brief "you need credentials" note.

## [0.1.0]

Initial release.
