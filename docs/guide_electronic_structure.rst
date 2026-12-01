Electronic structure
====================

Band structures, densities of states, effective masses, Fermi surfaces and chemical bonding. Every function here runs
on your computer from a Hamiltonian you already have; none of them uses credits.

The examples use a :class:`~tailwater.Material` called ``mat`` that has been computed (``mat.compute()``). Each method
also exists as a plain function that takes a Hamiltonian, for example ``tw.band_structure(hr, structure=...)``.

Band structures
---------------

.. code-block:: python

   bands = mat.bands()          # automatic high-symmetry path
   bands.plot(emin=-4, emax=4)
   print(bands.gap())

**Paths.** The automatic path follows the crystal's symmetry and is expressed in your cell's own reciprocal
coordinates. Slabs keep only the in-plane directions. To choose your own path, give a list of labelled points
(fractional coordinates); add ``"jump": True`` to break the line before a point:

.. code-block:: python

   path = [{"label": "Γ", "k": [0, 0, 0]},
           {"label": "X", "k": [0.5, 0, 0.5]},
           {"label": "L", "k": [0.5, 0.5, 0.5], "jump": True},
           {"label": "Γ", "k": [0, 0, 0]}]
   mat.bands(path=path).plot()

``density`` sets the number of k-points per unit length of the path (default 40).

**Fat bands.** ``project`` colours each band by its orbital character:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``project=``
     - Groups
   * - ``"element"``
     - one colour per element
   * - ``"shell"``
     - s, p, d (and s′, p′ where present)
   * - ``"element_shell"``
     - every element–shell combination, such as Ga-s or As-p
   * - ``"atoms"`` with ``atoms=[...]``
     - the atoms you list, for example the atoms near a defect

**Comparing Hamiltonians.** :func:`tailwater.plot_bands` overlays several band structures on one path, for example
the predicted bands against a DFT Wannierization or a fine-tuned model:

.. code-block:: python

   tw.plot_bands([mat.bands(which="raw"), mat.bands(which="finetuned")])

**Large cells.** Above 3000 orbitals, only the bands nearest the energy zero are computed (60 by default,
``n_bands=``), which keeps band structures of large supercells fast.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`SeeK-path <ref-seekpath>`
   - :ref:`spglib <ref-spglib>`

   For the automatic high-symmetry path.

Density of states
-----------------

.. code-block:: python

   dos = mat.dos(mesh=16, emin=-6, emax=6)
   dos.plot()
   print(dos.electrons_below(0.0))

``mesh`` is the k-point grid: a single number for a cubic grid or three numbers. Slabs and wires use one point along
their vacuum directions automatically.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Effect
   * - ``smearing="tetrahedron"``
     - The default. Accurate without broadening, but needs at least two k-points along every periodic direction.
   * - ``smearing="gaussian"``, ``sigma=``
     - Gaussian broadening of width ``sigma`` (eV).
   * - ``method="auto"``
     - Exact diagonalization up to a few thousand orbitals, the kernel polynomial method (KPM) above.
   * - ``project=``
     - A projected DOS, with the same groups as fat bands. The parts add up to the total.

**Counting electrons.** ``electrons_below(0.0)`` counts the occupied states, which is a quick way to check the
filling. Note that the basis includes some semicore states: copper, for example, has 19 states below its Fermi
level, not 11, because its 3s and 3p levels are part of the basis.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`Blöchl, Jepsen and Andersen 1994 <ref-tetrahedron>`
   - :ref:`Weiße et al. 2006 <ref-kpm>`

   The tetrahedron method (default), or the kernel polynomial method for large cells.

Local density of states
-----------------------

Where in the cell do the states at a given energy sit? :meth:`Material.ldos <tailwater.Material.ldos>` resolves the
DOS per atom or per species, and :func:`tailwater.ldos_map` gives the weight of each atom in an energy window, ready
for a structure viewer:

.. code-block:: python

   ldos = mat.ldos(by="species", k_mesh=(8, 8, 8))           # also by="atom" or by="shell"
   weights = tw.ldos_map(mat.hr, energy=0.0, width=0.1, structure=mat.structure)

Effective masses and band edges
-------------------------------

.. code-block:: python

   masses = mat.effective_masses()
   print(masses.summary())

By default this finds the valence-band maximum and the conduction-band minimum, refines their positions, and
reports the effective masses along the principal directions together with the full mass tensor. To get the mass of
a particular band at a particular k-point instead:

.. code-block:: python

   mat.effective_masses(k=[0, 0, 0], band=4)

:func:`tailwater.band_extrema` returns the band edges alone (positions and energies), and ``bands.gap()`` the gap
along the path.

The Fermi level
---------------

The energy zero is already the Fermi level for metals and the valence-band maximum for gapped systems, so you
normally need nothing more. To place the Fermi level for a different electron count, for example a doped system or a
model restricted to a few bands, use :func:`tailwater.fermi_from_Hk` with an explicit number of occupied states:

.. code-block:: python

   res = tw.fermi_from_Hk(mat.hr, n_occ=20, kmesh=(12, 12, 12))
   print(res)

Fermi surfaces
--------------

.. code-block:: python

   fs = mat.fermi_surface(n=32, color="velocity")
   fs.plot()
   fs.to_bxsf("Cu.bxsf")          # open in XCrySDen or FermiSurfer

``n`` is the grid size per direction (6 to 64), ``level`` the energy of the surface (default 0, the Fermi level),
and ``color`` either ``"band"`` or ``"velocity"`` (the Fermi velocity).

Chemical bonding (COHP)
-----------------------

Crystal orbital Hamilton populations show which bonds are bonding or antibonding at each energy:

.. code-block:: python

   result = mat.cohp(nk=12)

Bonds are detected automatically from the nearest-neighbour shell. ``cutoff=`` (Å) sets an absolute bond length
instead, and ``energy_range=(emin, emax)`` restricts the window. The result also contains the projected DOS by atom
and orbital. Compare integrated COHP values only between materials described in the same orbital basis.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`Dronskowski and Blöchl 1993 <ref-cohp>`
