Phonons and electron–phonon coupling
====================================

Lattice dynamics come from an interatomic potential, and the electronic part from Tailwater Hamiltonians. Together
they give the electron–phonon coupling strength λ, the superconducting Tc and the phonon-limited resistivity of
metals. These calculations need the ``[phonons]`` extra, and ``[mace]`` for the MACE potentials (:doc:`installation`).

Interatomic potentials
----------------------

Any ASE calculator works. Tailwater provides shortcuts for the machine-learned MACE potentials.

.. _mace-mh1-licence:

.. warning::

   **MACE-MH-1 is for non-commercial academic research only.** It is not part of Tailwater and is not covered by
   Tailwater's licence. It is downloaded from its authors the first time you use it, and it is released under the
   `Academic Software License (ASL) <https://github.com/gabor1/ASL>`_. The ASL allows non-commercial research at
   educational, non-profit, charitable or governmental institutions. It does not allow use by or for a company,
   paid services, or work that improves a commercial product. By using MACE-MH-1 you accept its terms, and you are
   responsible for checking that your use qualifies.

   ``mlip.mh1_calculator()`` uses MACE-MH-1, and so do ``Material.relax()`` and ``Material.phonons()`` **unless you
   choose another potential**. For any other use, use a potential whose licence allows it, as shown below, or ask the
   MACE authors for a commercial licence.


.. code-block:: python

   from tailwater import mlip

   calc = mlip.mace_calculator("my_model.model")           # your own MACE model
   calc = mlip.calculator_from_file("my_calc.py")          # a file that defines get_calculator(device)

   # non-commercial academic research only (see the warning above)
   calc = mlip.mh1_calculator(head="matpes_r2scan")        # MACE-MH-1, r2SCAN level
   calc = mlip.mh1_calculator(head="omat_pbe")             # MACE-MH-1, PBE level

With the ``Material`` class, name your potential explicitly:

.. code-block:: python

   relaxed = mat.relax(model="mace_file", file="my_model.model", head=None)
   relaxed = mat.relax(model="python", file="my_calc.py")
   ph = relaxed.phonons(model="python", file="my_calc.py")

The r2SCAN head avoids the softening of phonon frequencies typical of PBE (about 7 %), which matters for dielectric
constants. The PBE head matches most published DFT phonons. Both heads belong to MACE-MH-1.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`MACE <ref-mace>`
   - :ref:`MACE-MH-1 <ref-mace-mh1>`
   - :ref:`r²SCAN <ref-r2scan>`
   - :ref:`ASE <ref-ase>`

   For the MACE potentials; cite r²SCAN when you use the ``matpes_r2scan`` head.

Relaxing a structure
--------------------

.. code-block:: python

   relaxed, info = mlip.relax(atoms, calc, mode="cell", fmax=0.01)
   print(info["converged"], info["steps"])

``mode="atoms"`` keeps the cell fixed (for example at an experimental lattice constant), ``"cell"`` relaxes the cell
too and never strains across vacuum in slabs and wires.

Phonons
-------

**Dispersion and density of states.**

.. code-block:: python

   from tailwater import phonons

   ph = phonons.force_constants(atoms, calc, supercell=(4, 4, 4))
   disp = phonons.dispersion(ph, structure=atoms)          # along the automatic high-symmetry path
   freqs, dos = phonons.phonon_dos(ph, mesh=(16, 16, 16))

Imaginary frequencies (shown as negative) mean the structure is not at a minimum of the potential: relax it first,
or use a larger supercell.

**Zone-centre modes** for dielectric calculations: :func:`~tailwater.phonons.gamma_phonons` (see
:doc:`guide_optics_dielectric`).

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`phonopy <ref-phonopy>`
   - :ref:`spglib <ref-spglib>`

Electron–phonon coupling in metals
----------------------------------

:func:`tailwater.eph.run` computes the coupling by finite differences: it compares Tailwater Hamiltonians of a
supercell with each atom displaced slightly, combines them with the phonons, and integrates over the Fermi
surface.

.. code-block:: python

   from tailwater import eph

   client = tw.Client(hop_threshold=-1.0)                  # needs the uncut Hamiltonian
   al = tw.structure.read("Al.cif")

   ph = eph.phonon_grids(al, calc)                         # phonons on the q-grids the integration uses
   print(eph.run(al, client, ph, dry_run=True))            # how many credits the run needs

   r = eph.run(al, client, ph, out_dir="runs/Al/eph")
   print(r.summary())
   r.plot_a2f()                                            # the Eliashberg function

**Results.** ``r.lambda_ep`` (coupling strength λ), ``r.omega_log_meV`` (logarithmic average phonon frequency),
``r.tc`` (Tc from the Allen–Dynes formula for each value of the Coulomb parameter μ*) and the transport coupling
``r.lambda_tr``.

**Resistivity.** ``r.rho(t_min, t_max, t_step, rho0)`` returns the phonon-limited resistivity over a temperature
range, adding a residual resistivity ``rho0`` (μΩ cm) if you give one. It reuses the finished run, so changing the
temperature range costs nothing.

**Settings.** Sensible defaults are chosen from the cell size: for a one-atom cell, a 72³ electron grid and a
4 × 4 × 4 displacement supercell; for larger cells, coarser grids. Override them with ``N`` (displacement supercell),
``nk`` and ``nq`` (electron and phonon grids; ``nk`` must be a multiple of ``nq``), and ``mu_star`` for the Tc values.

``mu_mode="zero"`` (the default) evaluates the coupling at the Hamiltonian's own Fermi level; ``"neutral"`` places the
Fermi level from the electron count of the neutral cell instead.

.. note::

   Electron–phonon results depend on the quality of both the phonons and the Hamiltonian, and on convergence.
   Check that λ is stable when you increase the displacement supercell and the k-grid before you rely on it.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`phonopy <ref-phonopy>`
   - :ref:`Allen and Dynes 1975 <ref-allendynes>`
   - :ref:`McMillan 1968 <ref-mcmillan>`
   - :ref:`Blöchl, Jepsen and Andersen 1994 <ref-tetrahedron>`
