Fine-tuning
===========

Fine-tuning adapts the model's output layer to targets you choose, while keeping everything it has learned about
chemistry. There are two uses:

- **Fitting your own DFT.** Make the model reproduce your DFT results for a family of materials, then use it on new
  structures of that family.
- **Subspace projection.** Build a compact model that reproduces one material's bands in an energy window around
  the Fermi level.

Fine-tuning runs on your own computer (a GPU helps but is not required). The result is a small file that you pass to
the client; the service then applies it in place of the standard output layer.

Fitting your own DFT results
----------------------------

You can fit either Wannier Hamiltonians or plain DFT eigenvalues.

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Wannier targets
     - Eigenvalue targets
   * - DFT work needed
     - SCF, NSCF and Wannier90
     - One SCF on a k-grid
   * - What is fitted
     - The Hamiltonian and its bands
     - The bands only
   * - Best for
     - Close agreement with your Wannier models
     - Many materials at low cost

Step 1: write the DFT inputs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:mod:`tailwater.dft` writes ready-to-run Quantum ESPRESSO or VASP inputs for a folder of structures, one sub-folder
per material, with a README giving the run order:

.. code-block:: python

   from tailwater import dft

   dft.write_wannier_inputs("structures/", "dft_wannier/", code="qe")       # Wannier targets
   dft.write_eigenvalue_inputs("structures/", "dft_eigs/", code="vasp")     # eigenvalue targets

The inputs use spin–orbit coupling, like the model. The Wannier projections follow the model's orbital basis atom
by atom, including the extra s′ and p′ shells where the model uses them (see :doc:`concepts`), so the resulting
Hamiltonians match the model orbital for orbital. The result lists each material's basis, for example
``Mo: s p d s′``.

.. tip::

   The extra s′ and p′ shells are written as a second projection line for the same atom with ``r=2``. After your
   first Wannierization of such a material, check that the s′ orbital sits at the valence s energy before you use
   the result as a target.

Step 2: run the DFT
~~~~~~~~~~~~~~~~~~~

Run the calculations as described in the README in each folder. A helper script, ``set_fermi.py``, fills in the
Fermi energy and the frozen disentanglement window from each SCF output.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`Quantum ESPRESSO <ref-qe>`
   - :ref:`VASP <ref-vasp>`
   - :ref:`Wannier90 <ref-wannier90>`

   The DFT and Wannier codes you ran.

Step 3: fine-tune
~~~~~~~~~~~~~~~~~

**On eigenvalues:**

.. code-block:: python

   client = tw.Client()
   head = dft.finetune_on_dft("dft_eigs/", client, num_epochs=40, e_lo=-3, e_hi=3)

:func:`~tailwater.dft.read_eigenvalues` reads each run (VASP ``vasprun.xml``, Quantum ESPRESSO XML or ``EIGENVAL``)
and puts the eigenvalues on Tailwater's energy zero. ``e_lo`` and ``e_hi`` set the energy window that is fitted.

**On Wannier Hamiltonians:**

.. code-block:: python

   targets = tw.prepare_finetune_targets_from_directory(
       "dft_wannier/", generate_embedding=True, user=client.user, password=client.password)

   head = tw.finetune_heads_multi(
       targets, start_lr=1e-3, end_lr=1e-5, num_epochs=50,
       energy_range=(-2, 2), decay_sigma=1.0, device="cpu", save_path="ft_out")

Each sub-folder holds one material: its ``.win`` file and its Hamiltonian (``_hr.dat``, HDF5 or ``.npz``).
``generate_embedding=True`` fetches the model's description of each structure from the service (one credit per
material, cached). Keep a few materials aside as ``val_targets`` to check that the fit carries over to structures it
has not seen.

Step 4: test on held-out materials
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before using the head, check it on materials it was not trained on, laid out like the training folder. This is the
desktop app's *Test on held-out set*:

.. code-block:: python

   res = dft.test_head("dft_wannier_test/", head, client, e_lo=-3, e_hi=3, compare_raw=True, out_dir="heldout")
   print(res.summary())                     # MAE per material and for the set, with and without the head
   res.plot("Al").figure.savefig("Al_heldout.png")

With ``target="wannier"`` (the default) each material's bands along the standard k-path are compared with its
reference Hamiltonian, referenced to the Fermi level in the ``.win`` file. With ``target="eigenvalues"`` the folder
holds DFT runs, and the model's eigenvalues at the DFT k-points are compared with DFT, matched as in training. The MAE
is taken over the energy window ``e_lo``–``e_hi``. Each structure costs one credit with the head, and one more
without it when ``compare_raw`` is on (the default for eigenvalues).

Step 5: use the fine-tuned model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   hr = client.compute(tw.structure.read("new_material.cif"), head=head)

   ft_client = tw.Client(head=head)          # or for every call of a client

A fine-tuned model belongs to the model it was trained from. If you change models, fine-tune again.

Subspace projection
-------------------

Subspace projection fits the output layer so that one material's bands inside an energy window are reproduced as
closely as possible. Use it for a compact, accurate description of the states near the Fermi level:

.. code-block:: python

   mat.subspace(-2.0, 2.0, num_epochs=200)
   tw.plot_bands([mat.bands(which="raw"), mat.bands(which="projected")])

This uses one credit (to fetch the inputs the fit needs) and adds the projected Hamiltonian as ``"projected"``.

Tips
----

- **Energy window.** Fit the window that matters for your property. A wide window spreads the fit over more bands.
- **Validation.** Always hold back some materials and compare their bands before and after fine-tuning.
- **Energy zero.** DFT eigenvalues are aligned automatically (valence-band maximum for gapped systems, Fermi level
  for metals). For Wannier targets, make sure each ``.win`` file contains the ``fermi_energy`` of its DFT run.
- **The long-range correction stays in place.** Fine-tuning keeps the built-in band alignment, so the Hamiltonian
  the service returns with your fine-tuned model is exactly the one you fitted.
