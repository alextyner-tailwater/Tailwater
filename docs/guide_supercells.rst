Supercells and defects
======================

Larger and imperfect systems — supercells, slabs, wires, nanoparticles, vacancies and disorder — can be built
directly from the Hamiltonian of a small cell. These operations are exact and free: they rearrange the Hamiltonian
you already have, so no new call to the service is needed.

Changing the chemistry is different. Substitutions and interstitials change the atoms themselves, so the new
structure needs its own Hamiltonian from the service.

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Operation
     - How
     - New Hamiltonian needed?
   * - Supercell (any integer matrix)
     - ``derive_supercell``
     - No
   * - Slab or wire (open boundaries)
     - ``derive_supercell(..., open_axes=...)``
     - No
   * - Shape cut (cylinder, sphere, polygon)
     - ``tailwater.finite.cut_region``
     - No
   * - Vacancy
     - ``derive_defects(remove=...)``
     - No
   * - On-site energy shift
     - ``derive_defects(shifts=...)``
     - No
   * - Anderson disorder
     - ``derive_defects(anderson=...)``
     - No
   * - Substitution, interstitial, adatom
     - ``derive_substitution``
     - Yes, one call

Supercells
----------

A supercell is given by an integer matrix whose rows are the new cell vectors in units of the current ones:

.. code-block:: python

   import numpy as np

   big = mat.derive_supercell(np.diag([3, 3, 3]))       # 3 x 3 x 3 supercell
   big.bands().plot()                                   # folded bands, identical physics

Every ``derive_`` method returns a new :class:`~tailwater.Material` that already carries its Hamiltonian, so you can
analyse it straight away.

Slabs and wires
---------------

``open_axes`` lists the supercell directions to cut. Hoppings across those faces are removed and vacuum is added:

.. code-block:: python

   slab = mat.derive_supercell(np.diag([1, 1, 8]), open_axes=[2], vacuum=15.0)        # 8-cell slab
   ribbon = graphene.derive_supercell(np.diag([1, 12, 1]), open_axes=[1])             # zigzag ribbon
   wire = mat.derive_supercell(np.diag([4, 4, 1]), open_axes=[0, 1])                  # 4 x 4 wire

A slab built this way has bulk-like surfaces without any relaxation or reconstruction. For a relaxed or
reconstructed surface, build the slab structure yourself and compute it with the service.

Shapes
------

To cut a wire with a round cross-section, or a nanoparticle, keep only the atoms inside a shape:

.. code-block:: python

   from tailwater import finite

   atoms, hr, n_removed = finite.cut_region(
       wire.atoms, wire.hr, {"shape": "cylinder", "axis": 2, "radius": 6.0})

``"cylinder"`` and ``"polygon"`` (with ``"vertices"`` in Å) cut a prism along ``axis``; ``"sphere"`` cuts a particle.

Vacancies, on-site shifts and disorder
--------------------------------------

.. code-block:: python

   defect = big.derive_defects(
       remove=[0],                              # vacancy: delete atom 0
       shifts={5: 0.3},                         # raise every orbital of atom 5 by 0.3 eV
       anderson={"W": 0.5, "seed": 1},          # random on-site energies in [-W/2, W/2]
   )
   defect.dos(mesh=4).plot()

Anderson disorder can be restricted to some elements with ``"species": ["Ga"]``. Use different ``seed`` values to
average over disorder configurations.

Substitutions and interstitials
-------------------------------

.. code-block:: python

   doped = big.derive_substitution(changes={0: "Ge"})                    # atom 0 becomes Ge
   with_h = big.derive_substitution(additions=[("H", [0.25, 0.25, 0.25])])  # interstitial, fractional position
   doped.compute()                                                        # one call to the service

Consider relaxing the structure after a substitution or interstitial before computing it. :doc:`guide_phonons_eph`
shows how to relax with a machine-learned potential.
