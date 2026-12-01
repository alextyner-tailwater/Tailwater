Example scripts
===============

The package comes with runnable example scripts in its ``examples/`` folder (also in the source distribution on PyPI).
Each script is self-contained: replace the structure file with your own and run it.

Recommended starting points
---------------------------

These scripts use the current interface (:class:`~tailwater.Client` and :class:`~tailwater.Material`) and follow the
chapters of this manual.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Script
     - What it shows
   * - ``20_client_and_material.py``
     - From a structure to bands and DOS; checking whether a structure needs the long-range correction.
   * - ``21_masses_fermi_surface.py``
     - Effective masses of GaAs and the Fermi surface of copper.
   * - ``22_supercells_defects.py``
     - A graphene ribbon, vacancies with disorder, and a nitrogen substitution.
   * - ``23_transport_wannierberri_kpm.py``
     - Anomalous Hall conductivity of iron, the dielectric function of silicon, and KPM conductivity of a large cell.
   * - ``24_negf_device.py``
     - A gated, biased copper device: transmission, current and a current map.
   * - ``25_dielectric_born_scph.py``
     - Born charges and the static dielectric constant of rutile TiO₂, with soft modes renormalized at 300 K.
   * - ``26_eph_finite_difference.py``
     - Electron–phonon coupling, Tc and resistivity of aluminium.
   * - ``27_hubbard_u.py``
     - A Hubbard U on antiferromagnetic NiO.
   * - ``28_dft_inputs_and_finetune.py``
     - Writing DFT inputs, reading eigenvalues and fine-tuning on them.
   * - ``29_long_range_auto.py``
     - The long-range report for a Si | SiO₂ interface.

Further examples
----------------

These scripts work with Hamiltonian files directly and show the individual calculators and conversions.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Script
     - What it shows
   * - ``01_basic_api_call.py``
     - The lower-level request function, :func:`tailwater.tw_api_call`, and the files it returns.
   * - ``02_subspace_projection.py``
     - Subspace projection from the files of one request.
   * - ``03_surface_analysis.py``
     - Bulk DOS, surface Green's function and Fermi-arc maps with the calculator classes.
   * - ``04_band_structure.py``
     - Band structures along manual and automatic paths with the ``BandStructure`` calculator.
   * - ``05_kwant_scattering.py``
     - A Kwant scattering calculation built from a Tailwater Hamiltonian.
   * - ``06_wannierberri_conductivity.py`` – ``09_optical_conductivity.py``
     - WannierBerri calculations set up by hand: conductivity, spin Hall, quantum geometry and optical response.
   * - ``10_multi_material_finetune.py``
     - Fine-tuning on Wannier targets for several materials.
   * - ``11_cohp_bonding.py``
     - Bonding analysis (COHP).
   * - ``11_local_dos.py``
     - Local DOS per species and orbital, per-atom maps and real-space fields for visualization.
   * - ``11_surface_charge_density.py``
     - Surface charge-density maps of an (hkl) slab.
   * - ``12_zero_field_lineup.py``
     - Band alignment of a heterostructure from the Hamiltonian.
