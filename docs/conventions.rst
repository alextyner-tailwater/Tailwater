Conventions and units
=====================

The conventions every Tailwater function follows. :doc:`concepts` explains them more gently.

Energies
--------

- Unit: eV.
- Zero: the Fermi level for metals; the valence-band maximum for semiconductors and insulators. Set by the service and
  kept by every analysis.
- Hubbard parameters, potentials, gates and biases: eV (biases in V, applied as ±V/2 on the two leads).

Lengths and structures
----------------------

- Unit: Å.
- Structures are used exactly as given: no reduction to a primitive cell, no standardization, atoms in the order of
  your file.
- A direction with a vacuum gap of at least 5 Å is treated as non-periodic (slabs, wires, particles).

k-points
--------

- Fractional coordinates in the reciprocal basis of **your structure's own cell**.
- Cartesian :math:`\mathbf{k} = \mathbf{f}\,B` with :math:`B = 2\pi A^{-T}` (rows are vectors), in Å⁻¹.

The Hamiltonian
---------------

- Stored matrix element :math:`(v, i, j, \mathbf{R})` is :math:`\langle i, \mathbf{0}|H|j, \mathbf{R}\rangle`, with
  :math:`\mathbf{R}` in units of the cell vectors.
- :math:`H(\mathbf{k}) = \sum_\mathbf{R} e^{2\pi i\,\mathbf{k}\cdot\mathbf{R}} H(\mathbf{R})`, without orbital positions in
  the phase (the Wannier90 and tbmodels convention).
- Only one of each :math:`\pm\mathbf{R}` pair is stored; the other is its Hermitian conjugate.
- Orbital centres are stored in Cartesian coordinates (Å).

Orbitals and spin
-----------------

- Spin–orbit coupling is always included. Orbitals come in pairs: index = 2 × spatial orbital + spin (up, down).
- Spatial orbitals on each atom, in order: s; p\ :sub:`z`, p\ :sub:`x`, p\ :sub:`y`; d\ :sub:`z²`, d\ :sub:`xz`,
  d\ :sub:`yz`, d\ :sub:`x²−y²`, d\ :sub:`xy`; then s′ and p′ where present.
- Which shells each atom carries: :func:`tailwater.model_projections`.

Units of results
----------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Quantity
     - Unit
   * - Density of states
     - states/eV per cell (spin included)
   * - Conductivity, optical conductivity
     - S/cm
   * - Hall conductivity
     - S/cm/T
   * - Spin Hall conductivity
     - (ħ/e) S/cm
   * - Transmission
     - per transverse cell (dimensionless)
   * - Current, conductance
     - A, S
   * - Effective masses
     - :math:`m_e`
   * - Phonon frequencies
     - THz, cm⁻¹, meV
   * - Born effective charges
     - elementary charge :math:`e`
   * - Resistivity
     - μΩ cm
   * - Masses of atoms
     - atomic mass units

Physical constants are CODATA 2018 (:mod:`tailwater.constants`).
