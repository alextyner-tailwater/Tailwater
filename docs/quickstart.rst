Your first calculation
======================

This tutorial takes silicon from a structure file to a band structure, a density of states and effective masses.
It uses one credit and takes a few minutes. You need Tailwater installed (:doc:`installation`) and your
credentials saved (:doc:`account`).

1. Load a structure
-------------------

Tailwater reads any format that pymatgen or ASE can read: CIF, POSCAR, XYZ and more. Save this two-atom primitive
cell of silicon as ``Si.cif``, or use your own file:

.. code-block:: text

   data_Si
   _cell_length_a 3.8403
   _cell_length_b 3.8403
   _cell_length_c 3.8403
   _cell_angle_alpha 60
   _cell_angle_beta 60
   _cell_angle_gamma 60
   _symmetry_space_group_name_H-M 'P 1'
   loop_
   _atom_site_label
   _atom_site_type_symbol
   _atom_site_fract_x
   _atom_site_fract_y
   _atom_site_fract_z
   Si1 Si 0.00 0.00 0.00
   Si2 Si 0.25 0.25 0.25

.. tip::

   Tailwater computes the cell exactly as you give it. A CIF written in the conventional cubic setting holds eight
   silicon atoms instead of two, which costs more to compute and folds the bands. Use the primitive cell unless you
   need the larger one.

Then create a :class:`~tailwater.Material`. It holds the structure, its Hamiltonians and every analysis you run on
it:

.. code-block:: python

   import tailwater as tw

   client = tw.Client()
   si = tw.Material.from_file("Si.cif", client=client, workdir="runs/Si")

``workdir`` is where results are written. It is optional.

2. Get the Hamiltonian
----------------------

.. code-block:: python

   si.compute()
   print(si.hr)

``compute()`` sends the structure to the Tailwater service and stores the Hamiltonian it returns. This is the only
step that uses a credit. If you run the script again, the Hamiltonian comes from the local cache.

3. Band structure
-----------------

.. code-block:: python

   bands = si.bands(project="element")
   print(bands.gap())
   bands.plot()

The k-path is chosen automatically from the crystal's symmetry. ``project="element"`` colours the bands by the
character of each element ("fat bands"); ``"shell"`` splits them into s, p and d instead. ``gap()`` reports the band
gap and where the band edges are.

The energy zero is the top of the valence band, because silicon is a semiconductor. For a metal it is the Fermi
level.

4. Density of states
--------------------

.. code-block:: python

   dos = si.dos(mesh=16, project="shell")
   dos.plot(emin=-6, emax=6)
   print(dos.electrons_below(0.0))

``mesh=16`` samples the Brillouin zone on a 16 × 16 × 16 grid with the tetrahedron method. ``electrons_below(0.0)``
counts the states below the energy zero: for silicon that is the 8 valence electrons of the two atoms.

5. Effective masses
-------------------

.. code-block:: python

   print(si.effective_masses().summary())

This finds the valence-band maximum and the conduction-band minimum and reports the effective masses along the
principal directions.

6. Save a figure
----------------

Every result has a ``plot()`` method that draws on a Matplotlib axis, so you can combine them:

.. code-block:: python

   import matplotlib.pyplot as plt

   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
   bands.plot(ax=ax1)
   dos.plot(ax=ax2, emin=-6, emax=6)
   fig.savefig("runs/Si/bands_dos.png", dpi=150)

Results also have ``save()`` and ``to_csv()``. Saved results open in the Tailwater desktop app's Results panel.

Where next
----------

- :doc:`concepts` explains the Hamiltonian, its orbital basis and the energy zero.
- :doc:`guide_hamiltonians` covers models, caching and computing many structures.
- :doc:`guide_electronic_structure` goes further with bands, DOS, Fermi surfaces and bonding.
