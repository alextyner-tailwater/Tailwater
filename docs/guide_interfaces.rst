Interfaces and heterostructures
===============================

Band offsets, contacts and polar layers depend on electrostatics that reach beyond each atom's immediate
neighbourhood. Tailwater handles this in two parts: a band-alignment correction built into every Hamiltonian, and an
optional analysis step that adds interface dipoles and polar fields where they apply.

The built-in alignment
----------------------

Every Hamiltonian from the current Tailwater model already includes a smooth band-alignment correction: one energy
shift per atom, averaged over its neighbourhood. In a bulk crystal or a slab of one material it does nothing. In a
heterostructure it lines up the two materials, which gives band offsets without any further step.

To see the per-atom values, ask the client to return them:

.. code-block:: python

   client = tw.Client(return_long_range=True)
   hr = client.compute(tw.structure.read("Si_SiO2_interface.cif"))

The values come back with the Hamiltonian and are used by the report below.

The long-range report
---------------------

:func:`tailwater.long_range_auto.auto` examines the structure and the Hamiltonian, decides which corrections apply,
and reports each step. :func:`~tailwater.long_range_auto.plan` does the same without changing anything, so you can
check first:

.. code-block:: python

   from tailwater.long_range_auto import auto, plan

   atoms = tw.structure.read("Si_SiO2_interface.cif")
   print(plan(hr, atoms)["headline"])

   res = auto(hr, atoms, latents=hr.meta.get("long_range_latents"))
   print(res.summary())
   corrected = res.hr                          # the corrected Hamiltonian
   res.save("runs/Si_SiO2/long_range")

With a :class:`~tailwater.Material` the corrected Hamiltonian is stored as ``"long_range"``, ready to compare:

.. code-block:: python

   mat.long_range(latents=mat.hr.meta.get("long_range_latents"))
   tw.plot_bands([mat.bands(which="raw"), mat.bands(which="long_range")])

The steps
---------

Each step can be set to ``"auto"`` (the default: apply only when needed), ``"on"`` or ``"off"``:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Step
     - What it does
   * - ``alignment``
     - The band-alignment correction. It is already built into the Hamiltonian, so the report only shows it;
       ``"off"`` removes it, for comparison.
   * - ``dipole``
     - An interface dipole from the difference in oxygen density across an oxide contact. It is calibrated for
       SiO₂ | oxide interfaces and applies only there.
   * - ``polar``
     - A self-consistent electric field for layers of a polar compound, or slabs with vacuum, where the layers carry
       a significant bound charge.

.. code-block:: python

   res = auto(hr, atoms, latents=hr.meta.get("long_range_latents"), dipole="off", polar="on")

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`Kita and Toriumi 2009 <ref-kita>`

   When the interface-dipole step is applied.

Good practice
-------------

- Build interfaces with enough of each material on both sides (several nanometres) so the middle of each region is
  bulk-like.
- Check band offsets on a projected band structure or a layer-resolved local DOS
  (:doc:`guide_electronic_structure`).
- Fine-tuning keeps the built-in alignment in place, so a fine-tuned model applied by the service reproduces the
  Hamiltonian you fitted (:doc:`guide_finetuning`).
