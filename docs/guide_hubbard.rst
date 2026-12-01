Correlated materials: Hubbard U and U + V
=========================================

Transition-metal oxides and similar materials often need a Hubbard correction to open the right gap and form local
magnetic moments. Tailwater adds a static Hubbard U to the d shells, and optionally an inter-site V, on top of the
predicted Hamiltonian, and returns a corrected Hamiltonian you can analyse like any other.

The correction is a mean-field calculation with the Hamiltonian held fixed apart from the Hubbard terms. It is not a
charge-self-consistent DFT + U calculation, and not dynamical mean-field theory.

Hubbard U
---------

.. code-block:: python

   from tailwater import hubbard

   mat = tw.Material.from_file("NiO_AFM.cif", client=tw.Client())
   mat.compute()
   print(hubbard.d_elements(mat.hr, mat.structure))       # elements that can take a U: ['Ni']

   r = mat.hubbard({"Ni": 6.0}, mesh=6)
   print(r.summary())
   mat.bands(which="hubbard").plot()

``U`` is the effective Hubbard parameter :math:`U_\text{eff} = U - J` in eV (Dudarev form), applied to the full d shell
of every atom of that element. Only elements with a d shell in the basis can take a U.

When the calculation converges, the corrected Hamiltonian is stored as ``"hubbard"`` and every analysis can use it.
If it does not converge, no corrected Hamiltonian is produced; the summary explains why.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`Dudarev et al. 1998 <ref-dudarev>`

Hubbard U + V
-------------

An inter-site V between, for example, transition-metal and oxygen neighbours can improve gaps and hybridization:

.. code-block:: python

   from tailwater import hubbard_uv

   r = hubbard_uv.run(mat.hr, mat.structure, U={"Ni": 6.0},
                      V=[{"pair": "Ni-O", "V": 1.0, "cutoff": 2.5}], mesh=4)
   print(r.summary())
   corrected = r.hr

``cutoff`` (Å) selects which Ni–O pairs get the V; choose it just beyond the nearest-neighbour distance.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`Campo and Cococcioni 2010 <ref-campo>`

Settings
--------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Setting
     - Effect
   * - ``mesh``
     - k-grid for the occupations. Coarse grids converge more slowly; 4 to 6 is typical.
   * - ``seed="ferro"``, ``seed_eV``
     - Start from a ferromagnetic spin splitting to help a magnetic solution form.
   * - ``kT``
     - Smearing of the occupations (eV).
   * - ``maxiter``, ``tol``
     - Iteration limit and convergence tolerance (eV). Raise ``maxiter`` if the summary reports that the limit was
       reached.

**Magnetic order.** The magnetic order follows from the cell and the starting point. For an antiferromagnet, use a
cell that contains the magnetic unit cell (two Ni atoms for antiferromagnetic NiO).

**Choosing a solver.** :func:`tailwater.hubbard.run` uses a fast mixing scheme and switches automatically to a
robust variational solver if mixing does not converge (``solver="auto"``, the default). U + V always uses the
variational solver.
