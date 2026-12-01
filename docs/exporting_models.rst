Exporting to other codes
========================

A Tailwater Hamiltonian can be written in the formats used by the common tight-binding and Wannier tools, so you
can continue in software you already know.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Format or tool
     - Function
     - Needs
   * - Wannier90 ``_hr.dat``
     - :func:`tailwater.to_hr_dat`
     - nothing extra
   * - tbmodels HDF5
     - :func:`tailwater.to_hdf5`
     - nothing extra
   * - tbmodels ``Model``
     - :func:`tailwater.as_tbmodels`
     - nothing extra
   * - PythTB
     - :func:`tailwater.to_pythtb`
     - ``pip install pythtb``
   * - Kwant
     - :func:`tailwater.to_kwant`
     - Kwant (conda-forge)
   * - pybinding
     - :func:`tailwater.to_pb`
     - ``pip install pybinding-dev``
   * - WannierBerri
     - :func:`tailwater.transport.to_wannierberri`
     - ``tailwater[wb]``

Every function accepts a Hamiltonian object, a Tailwater ``.npz`` file, a tbmodels HDF5 file or a Wannier90
``_hr.dat``, and detects which it was given.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`Wannier90 <ref-wannier90>`
   - :ref:`TBmodels <ref-tbmodels>`
   - :ref:`PythTB <ref-pythtb>`
   - :ref:`Kwant <ref-kwant>`
   - :ref:`pybinding <ref-pybinding>`
   - :ref:`WannierBerri <ref-wannierberri>`

   The code you continue the calculation in.

Writing files
-------------

.. code-block:: python

   tw.to_hr_dat(mat.hr, "Si_hr.dat")          # Wannier90 format, readable by WannierTools, Z2Pack, ...
   tw.to_hdf5(mat.hr, "Si_hr.hdf5")           # tbmodels HDF5
   mat.hr.save("Si_hr.npz")                   # Tailwater's own compact format

The Tailwater ``.npz`` stores only the non-zero matrix elements, so it stays small for large cells. Read it back with
``tw.SparseHR.load("Si_hr.npz")``.

Converting to tight-binding libraries
-------------------------------------

.. code-block:: python

   model = tw.as_tbmodels(mat.hr)             # tbmodels.Model
   pythtb_model = tw.to_pythtb(mat.hr)        # PythTB model
   builder = tw.to_kwant(mat.hr)              # kwant.Builder
   lattice = tw.to_pb(mat.hr)                 # pybinding Lattice

Very small matrix elements can be dropped during conversion with ``hop_threshold=`` (eV), which speeds up the
target code. The default keeps everything above 10⁻¹² eV.

Large systems
-------------

Converting to tbmodels or PythTB creates dense matrices, which is fine for cells up to a few hundred atoms. For
larger systems, stay sparse: Tailwater's own analyses, Kwant and pybinding all work with sparse Hamiltonians, so a
cell with tens of thousands of orbitals remains practical. :doc:`performance` has more advice for large cells.

Conventions
-----------

Matrix elements are in eV and positions in Å. Orbitals come in spin pairs, in the order listed in :doc:`concepts`.
The phase convention is the Wannier90 one: :math:`H(\mathbf{k}) = \sum_\mathbf{R} e^{2\pi i\,\mathbf{k}\cdot\mathbf{R}}
H(\mathbf{R})`, without orbital positions in the phase. Codes that put the positions in the phase (pybinding, PythTB)
are handled by the converters, so band structures agree exactly. See :doc:`conventions` for the full list.
