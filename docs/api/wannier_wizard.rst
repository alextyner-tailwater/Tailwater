Surface and bulk calculators
============================

Calculator classes
------------------

``BulkDOS`` and ``BandStructure`` take a sparse ``.npz`` path or a ``SparseHR``
natively — the dense HDF5 the API emits only for small systems is never
required — as well as an HDF5 path or an in-memory ``tbmodels.Model``.

``SurfaceGreensFunction`` and ``FermiArcMap`` are sparse-native too: they build
their Lopez-Sancho layer blocks directly from the bulk ``H(R)`` as partial
Fourier sums at fixed perpendicular index, so no supercell is constructed and
no dense slab matrix is ever formed. ``SurfaceSpectralDensity`` still builds a
slab through tbmodels and needs a dense model, because its KPM recursion wants
the whole slab Hamiltonian rather than two blocks of it.
Every ``.run()`` returns a typed Result dataclass with raw NumPy arrays AND
matplotlib Figures.

``BulkDOS`` reports **states/eV per cell**: it integrates to ``num_wann``, and
``run()`` prints that sum rule. These are spinful SOC models, so do not apply a
factor of 2.

How the DOS is integrated
-------------------------

The exact engine uses the **linear tetrahedron method** by default (Lehmann &
Taut; Blöchl, Jepsen & Andersen, *PRB* **49**, 16223). Each microcell of the
k-mesh is cut into six tetrahedra, the bands are interpolated linearly inside
each, and the resulting piecewise-quadratic DOS is summed analytically. There is
**no broadening parameter**, and three things follow:

* A gap stays exactly empty. Gaussian smearing fills it with the tails of the
  states on either side — on MgSe at :math:`\sigma` = 50 meV that is
  :math:`2\times10^{-3}` states/eV of pure artifact inside a 2.29 eV gap.
* Van Hove singularities keep their shape instead of being rounded off.
* The k-convergence is far better, because the error is a property of the mesh
  rather than of a width you picked. Measured against a converged reference at
  0.1 eV viewing resolution:

  ===========  =========  ===============  ===============
  MgSe mesh    tetra      Gaussian 0.05    Gaussian 0.20
  ===========  =========  ===============  ===============
  4³            7.0 %      13.8 %           54.6 %
  8³            2.0 %      10.3 %           54.6 %
  12³           1.6 %      10.3 %           54.6 %
  ===========  =========  ===============  ===============

  The Gaussian columns stop improving: past a point the error is the smearing
  width, not the sampling, so adding k-points cannot help.

States are conserved to machine precision — the integrated DOS is accumulated on
the bin edges and differenced, so a band flatter than the energy grid still
deposits its full weight in one bin instead of falling between samples.

Pass ``sigma=`` or ``resolution=`` to get Gaussian smearing instead (useful when
you deliberately want a smooth curve at a stated resolution), or set
``smearing=`` explicitly. The tetrahedron method needs at least two k-points in
every direction; on a mesh with a collapsed direction ``BulkDOS`` says so and
falls back to smearing.

.. autoclass:: tailwater.wannier_wizard.BulkDOS
   :members:
   :show-inheritance:

.. autofunction:: tailwater.tetrahedron_dos

.. autoclass:: tailwater.wannier_wizard.SurfaceSpectralDensity
   :members:
   :show-inheritance:

.. autoclass:: tailwater.wannier_wizard.SurfaceGreensFunction
   :members:
   :show-inheritance:

.. autoclass:: tailwater.wannier_wizard.FermiArcMap
   :members:
   :show-inheritance:

   See :doc:`../guide_surfaces` for a worked Bi\ :sub:`2`\ Se\ :sub:`3`
   example, surface-basis guidance, and tips for choosing the energy
   and grid resolution.

.. autoclass:: tailwater.wannier_wizard.BandStructure
   :members:
   :show-inheritance:


Convenience function
--------------------

.. autofunction:: tailwater.wannier_wizard.bulk_band_structure


Result dataclasses
------------------

.. autoclass:: tailwater.wannier_wizard.BulkDOSResult
   :members:
.. autoclass:: tailwater.wannier_wizard.SurfaceSpectralDensityResult
   :members:
.. autoclass:: tailwater.wannier_wizard.SurfaceGreensFunctionResult
   :members:
.. autoclass:: tailwater.wannier_wizard.FermiArcMapResult
   :members:
.. autoclass:: tailwater.wannier_wizard.BandStructureResult
   :members:


k-path helper
-------------

.. autofunction:: tailwater.wannier_wizard.generate_k_path


Band edges
----------

Hamiltonians from the Tailwater service already have their energy zero at the valence-band maximum (gapped systems)
or the Fermi level (metals), so no alignment is needed for them (see :doc:`../concepts`). These helpers find band
edges, and align Hamiltonians from other sources, such as your own Wannier90 runs, in the same way.

.. autofunction:: tailwater.wannier_wizard.compute_band_edges

.. autofunction:: tailwater.wannier_wizard.align_to_vbm
