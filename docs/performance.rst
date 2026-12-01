Working with large systems
==========================

Tailwater Hamiltonians stay sparse, so supercells with thousands of atoms are practical on a workstation. This page
collects the settings that keep large and repeated calculations fast.

Requesting many Hamiltonians
----------------------------

- Use :meth:`~tailwater.Client.compute_many` to send several structures at once (``max_workers`` in parallel).
- Check the cost first with :meth:`~tailwater.Client.cost`, or ``dry_run=True`` on multi-structure workflows.
- Build supercells, slabs and defects from a small cell's Hamiltonian where you can (:doc:`guide_supercells`). It is
  exact and costs nothing.
- Large cells take longer on the service; the client waits longer for them automatically.

Band structures and DOS of large cells
--------------------------------------

- **Bands.** Above 3000 orbitals only the bands nearest the energy zero are computed (``n_bands``, default 60). Ask for
  this explicitly with ``near_fermi=True``.
- **DOS.** ``method="auto"`` switches to the kernel polynomial method above a few thousand orbitals. Its resolution is
  set by the number of moments; increase it for sharper features.
- **k-points.** A large supercell needs fewer k-points: the Brillouin zone shrinks as the cell grows. For cells larger
  than about 2 nm in every direction, a few k-points, or Γ alone, are often enough.
- **Fat bands** and projected DOS need full eigenvectors, which limits them to about 2000 orbitals.

Surface calculations
--------------------

The surface Green's function and Fermi-arc maps repeat the same calculation at every k-point. Add ``n_jobs=-1`` to
spread the k-points over all CPU cores:

.. code-block:: python

   res = mat.surface((0, 0, 1), energies=np.linspace(-1, 1, 201), n_jobs=-1)

This is typically 3 to 10 times faster and gives identical results. For runs that already take only a few seconds,
starting the worker processes can cost more than it saves.

``chunk_size`` sets how many energies are processed together for each k-point. Lower it if a dense energy grid on a
thick principal layer runs out of memory.

Transport
---------

- For WannierBerri calculations, start from the default grid (:func:`tailwater.transport.suggest_grid`) and use
  ``adpt`` refinement rather than a uniformly denser grid.
- For cells with tens of thousands of orbitals, use KPM conductivity (:doc:`guide_transport`).
- Quantum-transport devices with very wide leads run faster with the QuaTrEx engine, which can also use an NVIDIA
  GPU.

GPUs
----

Calculations that accept ``device=`` can run on an NVIDIA GPU with ``device="cuda"``, and fine-tuning can also use
Apple-silicon GPUs with ``device="mps"``. Everything works on the CPU.
