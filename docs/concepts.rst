Key concepts
============

A short tour of what Tailwater returns and the conventions every analysis follows. Reading this once will save you
time later.

The Hamiltonian
---------------

For each structure, Tailwater predicts a **tight-binding Hamiltonian** :math:`H(\mathbf{R})`: the matrix elements
between localized orbitals on every atom in one cell and in the cells around it. It is the same kind of object a
Wannier90 calculation produces from DFT, and it contains everything needed to compute electronic properties at any
k-point:

.. math::

   H(\mathbf{k}) = \sum_{\mathbf{R}} e^{2\pi i\, \mathbf{k}\cdot\mathbf{R}}\, H(\mathbf{R})

In Python the Hamiltonian is a :class:`~tailwater.SparseHR`. It stores only the non-zero elements, so it stays small
even for cells with thousands of atoms. You rarely need to touch it directly: every analysis takes it as input, and
:doc:`exporting_models` shows how to write it in other formats.

.. code-block:: python

   hr = client.compute(structure)
   print(hr.num_wann)            # number of orbitals (spin included)
   Hk = hr.Hk([0, 0, 0])         # H at the Gamma point, as a sparse matrix

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`Marzari et al. 2012 <ref-marzari2012>`

   For background on Wannier tight-binding Hamiltonians.

The orbital basis
-----------------

Every atom carries a fixed set of orbitals, chosen by element:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Elements
     - Orbitals
   * - H, He
     - s
   * - Li to Ca
     - s, p
   * - Sc and heavier
     - s, p, d

Some elements get **extra shells**, written s′ and p′, where one set of s or p orbitals is not enough:

- The Cu-type elements (Na, Mg, K, Ca, Co, Ni, Cu, Zn, Rh, Pd, Ag, Cd, Ir, Pt, Au, Hg) always carry s′ and p′.
- Elements such as Mo, Nb, W, Ti, V, Fe and Ru carry s′ when they sit among other metals. For these elements the
  plain s orbital describes a deep core-like state, and s′ is the valence s.

Spin–orbit coupling is always included, so every orbital appears twice (spin up and down). A silicon atom therefore
has 2 × 4 = 8 orbitals, a molybdenum atom in the bulk metal 2 × 10 = 20, and a copper atom 2 × 13 = 26.

You can ask which orbitals each atom of a structure gets:

.. code-block:: python

   tw.model_projections(structure)      # e.g. [['s', 'p', 'd', 's2'], ...] for bcc Mo (s2 is s′)

This matters when you compare with your own Wannier90 calculations or fine-tune the model
(:doc:`guide_finetuning`): :func:`tailwater.dft.write_wannier_inputs` writes DFT inputs in exactly this basis.

The energy zero
---------------

Energies are in electronvolts, and the zero is set by the service:

- for a **metal**, :math:`E = 0` is the Fermi level;
- for a **semiconductor or insulator**, :math:`E = 0` is the valence-band maximum.

Every analysis keeps this zero, so band structures, densities of states and transport results from different
materials can be compared directly. You do not need to shift energies yourself.

Units
-----

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Quantity
     - Unit
   * - Energy
     - eV
   * - Length, positions
     - Å
   * - Phonon frequencies
     - THz and cm⁻¹
   * - Conductivity
     - S/cm
   * - Effective masses
     - electron masses :math:`m_e`

k-points
--------

k-points are given in **fractional coordinates of your structure's own reciprocal lattice**, not of a standardized
cell. ``[0.5, 0, 0]`` is half-way along the first reciprocal-lattice vector of the cell you supplied. Automatic
paths (:func:`tailwater.structure.kpath`) are already expressed this way.

The built-in long-range correction
----------------------------------

Machine-learned Hamiltonians are built from each atom's local environment. Across an interface between two
materials, that alone does not line up their energy levels correctly. The current Tailwater model therefore adds a
smooth **band-alignment correction**, one constant per atom, to every Hamiltonian it returns.

In a bulk crystal, or a slab of a single material, the correction does nothing. At interfaces it aligns the two
sides. Further corrections for interface dipoles and polar layers are available as an analysis step: see
:doc:`guide_interfaces`.

Caching and reproducibility
---------------------------

Hamiltonians are cached by content: the structure (canonicalized), the model and the settings. The same request
always returns the same Hamiltonian, without a new call to the service. The cache lives in
``~/.cache/tailwater/hr``. To move it, set the ``TAILWATER_CACHE`` environment variable or pass
``Client(cache_dir=...)``; ``client.clear_cache()`` empties it.
