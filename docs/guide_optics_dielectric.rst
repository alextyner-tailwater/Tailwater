Optics and dielectric response
==============================

Optical spectra, the dielectric function, Born effective charges and the static dielectric constant. These
calculations need the ``[wb]`` extra, and the ionic parts also need ``[phonons]`` (:doc:`installation`).

Optical conductivity and the dielectric function
------------------------------------------------

.. code-block:: python

   import numpy as np

   eps = mat.transport("eps", nk=(24, 24, 24), omega=np.linspace(0.1, 6, 300), mu=0.5)
   eps.plot(components=[(0, 0)])

   sigma = mat.transport("optcond", nk=(24, 24, 24), omega=np.linspace(0.1, 6, 300))

``omega`` is the photon energy (eV). For a semiconductor, put the chemical potential ``mu`` inside the gap. ``eta``
sets the broadening and ``sc_eta`` the smearing used near band crossings. Converge the k-grid: optical spectra of
small-gap materials need dense grids.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`WannierBerri <ref-wannierberri>`

The static dielectric constant
------------------------------

For an insulator, the static dielectric constant is the sum of an electronic part and an ionic part:

.. math::

   \varepsilon_0 = \varepsilon_\infty + \varepsilon_\text{ionic}

- :math:`\varepsilon_\infty` (high-frequency, clamped ions) comes from the Hamiltonian's interband transitions.
- :math:`\varepsilon_\text{ionic}` comes from the polar phonon modes and the Born effective charges.

:func:`tailwater.dielectric.static` computes both. It needs the zone-centre phonons, which you can obtain from a
machine-learned potential or import from DFT. The example uses MACE-MH-1:

.. warning::

   MACE-MH-1 is licensed for non-commercial academic research only (:ref:`details <mace-mh1-licence>`). For any other
   use, replace ``calc`` with a potential whose licence allows it, or import phonons from DFT.

.. code-block:: python

   from tailwater import dielectric, mlip, phonons

   client = tw.Client(hop_threshold=-1.0)                     # Born charges need the uncut Hamiltonian
   calc = mlip.mh1_calculator(head="matpes_r2scan")           # academic, non-commercial use only
   atoms = tw.structure.read("GaAs.cif")

   ph = phonons.gamma_phonons(atoms, calc, supercell=(3, 3, 3), relax="atoms")
   r = dielectric.static(ph.structure(), client, phonons=ph, nk=12)
   print(r.summary())
   r.save("runs/GaAs/dielectric")

**How many credits?** Born charges compare Hamiltonians of slightly displaced structures: one for the reference and
six for each symmetry-inequivalent atom and displacement size. Check the cost before running:

.. code-block:: python

   print(dielectric.born_charges(atoms, client, dry_run=True))

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`WannierBerri <ref-wannierberri>`
   - :ref:`King-Smith and Vanderbilt 1993 <ref-kingsmith>`
   - :ref:`phonopy <ref-phonopy>`
   - :ref:`spglib <ref-spglib>`
   - :ref:`MACE <ref-mace>`
   - :ref:`MACE-MH-1 <ref-mace-mh1>`
   - :ref:`r²SCAN <ref-r2scan>`

   WannierBerri for ε∞, the Berry phase for the Born charges, phonopy for the phonons, and the potential you used (MACE-MH-1 with its r²SCAN head in this example).

Born effective charges only
---------------------------

.. code-block:: python

   born = dielectric.born_charges(atoms, client)
   print(born.summary())

The result includes the charge tensor of every atom and how well the acoustic sum rule is satisfied (the charges
of a neutral crystal should add up to zero).

High-frequency dielectric constant only
---------------------------------------

.. code-block:: python

   eps_inf = dielectric.eps_inf(hr, nk=12)          # 3 x 3 tensor

**Convergence.** :math:`\varepsilon_\infty` depends strongly on the k-grid for small-gap materials. If a cubic
crystal gives a visibly anisotropic tensor, the grid is too coarse; increase ``nk`` until the tensor is isotropic.

**Known limitation.** For oxides with closed-shell cations, such as MgO and Al₂O₃, the model's
:math:`\varepsilon_\infty` is too low. Give a value from experiment or DFPT instead:

.. code-block:: python

   r = dielectric.static("Al2O3.cif", client, phonons=ph, eps_inf_override=3.07)

Soft modes and temperature
--------------------------

Ferroelectric and incipient-ferroelectric oxides (rutile TiO₂, SrTiO₃) have soft polar modes whose harmonic
frequency is very low or imaginary, which makes :math:`\varepsilon_\text{ionic}` diverge.
:func:`tailwater.phonons.scph` renormalizes those modes at a finite temperature (single-mode self-consistent
phonons):

.. code-block:: python

   ph300 = phonons.scph(ph, calc, T=300, below_cm=250)
   r = dielectric.static(ph.structure(), client, phonons=ph300)

Alternatively, ``soft="exclude"`` leaves modes below ``threshold_cm`` out of the ionic sum, and the default
``soft="stop"`` stops with an explanation.

Phonons from DFT
----------------

To use phonons from your own DFT or DFPT calculation, load a phonopy file:

.. code-block:: python

   ph = phonons.from_phonopy("phonopy_params.yaml")      # also phonopy.yaml with FORCE_SETS / FORCE_CONSTANTS
