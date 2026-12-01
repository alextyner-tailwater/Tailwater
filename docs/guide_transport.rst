Transport
=========

Tailwater covers three kinds of transport calculation:

- **Bulk response** (conductivity, Hall and spin-Hall effects, nonlinear response) from WannierBerri, on a k-grid.
- **Kernel polynomial (KPM) conductivity** for very large or disordered cells.
- **Quantum transport** through a two-terminal device, with gates, bias and disorder (NEGF).

The bulk-response calculations need the ``[wb]`` extra (:doc:`installation`); the quantum-transport kwant engine needs
Kwant.

Bulk response with WannierBerri
-------------------------------

.. code-block:: python

   import numpy as np

   ohmic = mat.transport("ohmic", Efermi=np.linspace(-0.5, 0.5, 101), tau_fs=10.0)
   ohmic.plot()

:meth:`Material.transport <tailwater.Material.transport>` sets up WannierBerri with the right conventions for a
Tailwater Hamiltonian (orbital positions, spin operator) and returns results in SI-based units. When you do not give
a k-grid, it picks the same default as the desktop app; :func:`tailwater.transport.suggest_grid` shows that default.

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Calculation
     - Quantity
     - Unit
   * - ``ohmic``
     - Conductivity in the constant relaxation-time approximation (``tau_fs``)
     - S/cm
   * - ``hall``
     - Ordinary Hall conductivity
     - S/cm/T
   * - ``ahc``
     - Anomalous Hall conductivity (Berry curvature)
     - S/cm
   * - ``shc``
     - Spin Hall conductivity
     - (ħ/e) S/cm
   * - ``bcd``
     - Berry curvature dipole
     - dimensionless
   * - ``nldrude``
     - Nonlinear Drude response
     - S²/A
   * - ``dos``, ``cumdos``
     - Density of states and its integral
     - states/eV, electrons
   * - ``optcond``, ``eps``
     - Optical conductivity and dielectric function (see :doc:`guide_optics_dielectric`)
     - S/cm, —
   * - ``shc_dyn``, ``shift``, ``injection``
     - Frequency-dependent spin Hall, shift and injection currents
     - (ħ/e) S/cm, μA/V²

**Common options.**

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Option
     - Effect
   * - ``nk``
     - The k-grid, for example ``(24, 24, 24)``. Berry-curvature quantities need dense grids; increase until the
       result stops changing.
   * - ``Efermi``
     - Energies at which static quantities are evaluated (eV, relative to the energy zero).
   * - ``omega``, ``mu``
     - Photon energies (eV) and the chemical potential for frequency-dependent quantities.
   * - ``tau_fs``
     - Relaxation time (fs) for ``ohmic`` and ``hall``.
   * - ``kBT``
     - Temperature smearing (eV).
   * - ``adpt``
     - Adaptive refinement iterations around sharp features.
   * - ``tetra=True``
     - Tetrahedron integration (``dos``, ``cumdos``, ``ahc``, ``shc``).

Quantities that vanish by symmetry come out as zero: no Berry-curvature dipole in a centrosymmetric crystal, no
anomalous Hall conductivity in a non-magnetic one.

**Full control.** :func:`tailwater.transport.to_wannierberri` gives you the WannierBerri ``System`` with the
conversion done correctly, if you prefer to set up WannierBerri yourself.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`WannierBerri <ref-wannierberri>`
   - :ref:`TBmodels <ref-tbmodels>`

   Every calculation in this section runs WannierBerri.

KPM conductivity for large cells
--------------------------------

For supercells with tens of thousands of orbitals, such as amorphous or disordered materials, a k-grid becomes too
expensive. The kernel polynomial method works on the sparse Hamiltonian directly:

.. code-block:: python

   sig = mat.transport("kpm_dc", nk=1, moments=2048, energies=(-1, 1, 201))
   sig.plot()

``"kpm_dc"`` gives the DC conductivity against the Fermi energy and ``"kpm_optical"`` the optical conductivity.
``moments`` sets the energy resolution: more moments, finer detail.

.. note::

   KPM is meant for large cells, where disorder supplies the scattering. For a small, perfect crystal, use
   ``ohmic`` instead: KPM's DC conductivity there depends on the number of moments and is not a physical value.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`Weiße et al. 2006 <ref-kpm>`

Quantum transport through a device
----------------------------------

:class:`tailwater.negf.Device` builds a two-terminal device from the bulk Hamiltonian: a central region of
``n_device`` principal layers between two semi-infinite leads of the same material. You can add a gate, a bias and
disorder, then compute the transmission and the current:

.. code-block:: python

   from tailwater.negf import Device

   dev = mat.negf_device(miller=(0, 0, 1), n_device=20, width=(1, 1), periodic=(True, True), nk=8)
   dev.set_gate(0.5, 0.35, 0.65).set_bias(0.1).set_disorder(0.2, seed=1)

   r = dev.transmission(np.linspace(-1, 1, 201))
   print(r["conductance_S"], r["current_A"])
   dev.current_map(0.0, "current.png")            # where the current flows, at E = 0

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - Effect
   * - ``axis`` or ``miller``
     - The transport direction: a cell axis (0, 1, 2) or a crystal plane.
   * - ``n_device``
     - Length of the central region, in principal layers.
   * - ``width``, ``periodic``
     - Cross-section in cells, and whether each transverse direction is periodic (a film) or open (a wire).
   * - ``nk``
     - Transverse k-points for periodic directions.
   * - ``set_gate(V, start, stop)``
     - A potential ``V`` (eV) on the fraction ``start`` to ``stop`` of the device.
   * - ``set_bias(V)``
     - A linear voltage drop across the device; the leads shift by ±V/2.
   * - ``set_disorder(W, seed)``
     - Anderson disorder of strength ``W`` (eV) in the device.

**What you get.** The transmission T(E) per transverse cell, averaged over k (``r["T"]``), the reverse-direction
transmission as a built-in accuracy check (``r["reciprocity"]`` should be near zero), the conductance and, with a
bias, the Landauer current. For a perfect device, T is a whole number: the count of conducting channels.

**Engines.** ``dev.transmission(..., engine="kwant")`` (the default) uses Kwant's lead self-energies.
``engine="quatrex"`` uses QuaTrEx (qttools), which can run on NVIDIA GPUs and is faster for very wide leads; it needs
a separate QuaTrEx installation. Both engines give the same answer.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`Kwant <ref-kwant>`
   - :ref:`Caroli et al. 1971 <ref-caroli>`
   - :ref:`QuaTrEx <ref-quatrex>`
   - :ref:`Beyn 2012 <ref-beyn>`

   Kwant for the default engine; QuaTrEx and Beyn for ``engine="quatrex"``.
