Local density of states
=======================

Where do the states at a given energy live, and on what? These functions resolve
the DOS by **atom**, **species**, **orbital shell**, or any selection you write,
and give you the spatial picture as well as the curves.

Everything is sparse-native and obeys the same sum rules as the total DOS: the
group curves add up to it, per-orbital weights add up to it at each energy, and
the rendered field integrates back to that same number.

.. code-block:: python

    from tailwater import local_dos, ldos_map

    # Species-resolved curves. Pass the response meta.json's active_projections
    # (authoritative), or a pymatgen Structure for the element symbols.
    res = local_dos("wannier90_hr.npz", by="species",
                    active_projections=meta["active_projections"],
                    energies=(-10, 10))
    res.figure.savefig("ldos_species.png")

    # Per-atom weight in a window around one energy -> the spatial picture
    m = ldos_map("wannier90_hr.npz", energy=0.0, width=0.1, structure=structure)
    m.figure.savefig("ldos_map.png")     # matplotlib 3D scatter
    m.to_xyz("ldos.xyz")                 # extended XYZ for OVITO

    # The real-space field, and how it moves with energy
    vol = ldos_volume("wannier90_hr.npz", energy=0.0, sigma=0.6, ngrid=(64, 64, 64))
    vol.figure.savefig("ldos_slices.png")
    vol.to_cube("ldos.cube")             # volumetric data + atoms, for OVITO/VESTA

    results, fig = ldos_sweep("wannier90_hr.npz", energies=(-4, -2, 0, 2))

Grouping
--------

``by`` takes ``"species"``, ``"atom"``, ``"shell"``, ``"species-shell"`` or ``"all"``.
Every orbital lands in exactly one group, so the curves sum to the total DOS —
which is the check to run first, and what ``verbose`` prints.

For finer control, build the partition yourself with
:func:`~tailwater.orbital_groups` and a ``select`` predicate
``f(atom_index, species, shell) -> bool`` (e.g. "only the d shell of the
transition metals", "only atoms within 5 Å of the interface"), then pass it as
``groups=``.

Resolving orbitals onto atoms and shells needs either the response
``meta.json``'s ``active_projections`` (authoritative — and the only way to
identify the V4 ``s2``/``p2`` shells) or the per-orbital Wannier centres, which
the sparse ``.npz`` carries. A ``structure=`` supplies element symbols in the
latter case.

Engines
-------

``method="auto"`` diagonalises exactly below ``exact_max_orbitals`` and uses KPM
above, the same rule as :class:`~tailwater.BulkDOS`:

* **exact** — accumulates :math:`|\langle g|\psi_{nk}\rangle|^2` from the
  eigenvectors and integrates over the mesh tetrahedra, each weighted by its
  group's share at the four corners (see :class:`~tailwater.BulkDOS` for why the
  tetrahedron method is the default). So a gap stays empty in the partial DOS
  too, and no width has to be chosen. Cost is independent of how many groups you
  ask for. Passing ``sigma=`` switches this path to Gaussian smearing.
* **kpm** — Chebyshev moments with the probe vectors restricted to each group's
  orbitals, which estimates :math:`\mathrm{Tr}\,[P_g\,\delta(E-H)]`. O(N) per
  group, so it scales to large cells, but the cost grows with the NUMBER of
  groups — prefer coarse groupings (species rather than per-atom) at scale.

Both agree to well under a state: on MgSe, species-resolved integrals match to
0.004 states out of 16.

The real-space field
--------------------

:func:`~tailwater.ldos_volume` renders

.. math::

   \rho(\mathbf{r}) = \sum_g w_g(E)\, G_\sigma(\mathbf{r} - \mathbf{r}_g)

— each Wannier function as an isotropic Gaussian at its centre, weighted by its
spectral weight at ``E``. It is a *rendering* of where the states sit, not the
true :math:`|\psi(\mathbf{r})|^2`: the Wannier functions enter through their
centres and a chosen width ``sigma``, the same approximation
:func:`~tailwater.surface_charge_density` makes.

When the model carries a lattice the field is built on **one unit cell with
periodic wrapping**, summing over neighbouring images — so it integrates back to
the total DOS at that energy (0.1% low from the 4σ cutoff). Without a lattice it
falls back to a padded bounding box.

Visualisation
-------------

Three routes, in increasing order of effort:

* :attr:`~tailwater.LDOSVolumeResult.figure` — three maximum-intensity
  projections with the atoms overlaid. For a skewed cell the panels are drawn in
  **fractional** coordinates, because the grid axes are the lattice vectors;
  labelling them in Ångström would place the atoms wrongly.
* :meth:`~tailwater.LDOSVolumeResult.to_cube` — a Gaussian CUBE file carrying
  the volumetric data *and* the atoms, with the true (possibly skewed) voxel
  vectors. OVITO, VESTA, VMD and py3Dmol read it directly; in OVITO, load it and
  add a "Create isosurface" modifier.
* :meth:`~tailwater.LDOSMapResult.to_xyz` — extended XYZ with the LDOS as a
  per-atom property, for OVITO's colour coding when a per-atom view is enough.

Nothing in the package imports OVITO; ``examples/11_local_dos.py`` has an
optional scripted render that no-ops when OVITO is absent.

.. autofunction:: tailwater.ldos_volume

.. autofunction:: tailwater.ldos_sweep

.. autofunction:: tailwater.orbital_weights

.. autoclass:: tailwater.LDOSVolumeResult
   :members:

.. autofunction:: tailwater.local_dos

.. autofunction:: tailwater.ldos_map

.. autofunction:: tailwater.orbital_groups

.. autoclass:: tailwater.OrbitalGroups
   :members:

.. autoclass:: tailwater.LocalDOSResult
   :members:

.. autoclass:: tailwater.LDOSMapResult
   :members:
