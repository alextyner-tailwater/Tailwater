The desktop app and Python
==========================

Almost everything the Tailwater desktop app does is also available in Python, so you can start interactively in the
app and scale up, or automate, in scripts. Results saved from Python open in the app's Results panel.

In both, Hamiltonians come from the Tailwater service and every analysis runs on your computer.

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - App tab
     - Python
     - Manual chapter
   * - Structure
     - ``tw.structure.read``, ``Material.assess``, ``Client.compute``
     - :doc:`guide_hamiltonians`
   * - Supercell & defects
     - ``Material.derive_supercell``, ``derive_defects``, ``derive_substitution``; ``tailwater.finite``
     - :doc:`guide_supercells`
   * - Band structure
     - ``Material.bands``, ``tw.plot_bands``, ``Material.effective_masses``
     - :doc:`guide_electronic_structure`
   * - Density of states
     - ``Material.dos``, ``Material.ldos``, ``tw.ldos_map``
     - :doc:`guide_electronic_structure`
   * - Fermi surface
     - ``Material.fermi_surface``
     - :doc:`guide_electronic_structure`
   * - Surface
     - ``Material.surface``, ``tw.surface_frame``
     - :doc:`guide_surfaces`
   * - Bonding (COHP)
     - ``Material.cohp``
     - :doc:`guide_electronic_structure`
   * - Transport & optics
     - ``Material.transport``; ``tailwater.transport``
     - :doc:`guide_transport`, :doc:`guide_optics_dielectric`
   * - Quantum transport
     - ``Material.negf_device``; ``tailwater.negf.Device``
     - :doc:`guide_transport`
   * - Phonons & e-ph
     - ``Material.relax``, ``Material.phonons``, ``Material.eph``; ``tailwater.phonons``, ``tailwater.eph``,
       ``tailwater.mlip``
     - :doc:`guide_phonons_eph`
   * - Dielectric
     - ``tailwater.dielectric``; ``Material.dielectric``, ``Material.born_charges``
     - :doc:`guide_optics_dielectric`
   * - Hubbard U + V
     - ``Material.hubbard``; ``tailwater.hubbard_uv.run``
     - :doc:`guide_hubbard`
   * - Subspace projection
     - ``Material.subspace``
     - :doc:`guide_finetuning`
   * - Fine-tuning
     - ``tailwater.dft``; ``tw.finetune_heads_multi``; held-out test: ``tailwater.dft.test_head``
     - :doc:`guide_finetuning`
   * - Long-range report
     - ``Material.long_range``; ``tailwater.long_range_auto``
     - :doc:`guide_interfaces`
   * - Model
     - ``tw.list_models``, ``Client(model=...)``
     - :doc:`account`
   * - Results
     - ``result.save(...)``, ``tailwater.results.load_result``
     - —

Using the app's settings
------------------------

The ``Material`` methods accept the setting names the app uses, so you can copy values from the app's forms. For
example, these two calls are the same:

.. code-block:: python

   mat.dos(kmesh=[12, 12, 12], engine="kpm", kpm_nc=2048, kpm_nv=4)
   mat.dos(mesh=[12, 12, 12], method="kpm", kpm_moments=2048, kpm_vectors=4)

Likewise ``emin``/``emax`` (and ``n_energies``, ``n_e``, ``wmin``/``wmax``/``n_w`` where the app has them) work for
the DOS, real-space DOS, bonding, surface and transport methods; ``density_scale`` reproduces the app's band-structure
density; ``"kpm_cond"`` / ``"kpm_optcond"`` are accepted by ``Material.transport``; and the app's Hubbard names
(``u_eff``, ``nelectrons``, ``v_pairs``, ``restart``) work in ``Material.hubbard``.

Only in the app
---------------

A few tools have no Python equivalent yet:

- the EPW route for electron–phonon coupling (Python has the finite-difference route, ``Material.eph``);
- the TRIQS backend for Hubbard U;
- the 3D view of a quantum-transport device.

Saving results for the app
--------------------------

Most results have a ``save()`` method that writes the app's result format:

.. code-block:: python

   bands = mat.bands()
   bands.save("runs/Si/bands.json")

Open the folder in the app's Results panel to view, compare and export it. With
``Material(..., workdir="runs/Si", autosave=True)`` every result is saved automatically.
