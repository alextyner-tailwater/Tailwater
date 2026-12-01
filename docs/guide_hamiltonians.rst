Getting Hamiltonians
====================

Everything in Tailwater starts from a Hamiltonian predicted by the service. This chapter covers the two ways to ask
for one, the settings that change what you get back, and how to work with many structures at once.

Two ways to work
----------------

**Material** is the convenient route. It keeps a structure together with its Hamiltonians and exposes every
analysis as a method:

.. code-block:: python

   import tailwater as tw

   mat = tw.Material.from_file("GaAs.cif", client=tw.Client(), workdir="runs/GaAs")
   mat.compute()
   mat.bands().plot()

**Client** gives you the Hamiltonian directly. Use it when you want to pass the Hamiltonian to your own code or to
the analysis functions yourself:

.. code-block:: python

   client = tw.Client()
   hr = client.compute(tw.structure.read("GaAs.cif"))
   bands = tw.band_structure(hr, structure="GaAs.cif")

Both routes give identical results and share the same cache.

Structures
----------

Any of these work wherever Tailwater expects a structure:

- a file path (CIF, POSCAR, XYZ, or any format pymatgen or ASE reads);
- a pymatgen ``Structure``;
- an ASE ``Atoms`` object.

Tailwater uses the cell exactly as given: it does not reduce to a primitive cell or standardize the setting. A slab
or wire is recognized from its vacuum gaps (at least 5 Å) and treated as two- or one-dimensional automatically.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`pymatgen <ref-pymatgen>`
   - :ref:`ASE <ref-ase>`

   Tailwater reads and handles structures with pymatgen and ASE.

Client settings
---------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Setting
     - Effect
   * - ``model``
     - Which model predicts the Hamiltonian. Default: the current Tailwater model. ``"V4.0"`` selects the previous
       one.
   * - ``hop_threshold``
     - The service drops matrix elements smaller than 0.01 eV by default, which keeps files small. Use ``-1.0`` to
       keep every element. Electron–phonon coupling and Born effective charges need this "uncut" Hamiltonian.
   * - ``return_long_range``
     - Also return the per-atom long-range correction values, for the interface report in
       :doc:`guide_interfaces`.
   * - ``head``
     - A fine-tuned model file (see :doc:`guide_finetuning`). The service applies it in place of the standard
       output layer.
   * - ``cache_dir``, ``use_cache``
     - Where Hamiltonians are cached, and whether to use the cache at all.
   * - ``timeout``, ``retries``
     - How long to wait for the service (scaled up automatically for large cells) and how often to retry after a
       network error.

Settings given to :meth:`Client.compute <tailwater.Client.compute>` override the client's own for that call:

.. code-block:: python

   hr_uncut = client.compute(structure, hop_threshold=-1.0)

Computing many structures
-------------------------

:meth:`~tailwater.Client.compute_many` sends several structures at once and returns their Hamiltonians in the same
order. Structures already in the cache cost nothing, and identical structures are computed only once:

.. code-block:: python

   structures = [tw.structure.read(f) for f in ["Si.cif", "Ge.cif", "GaAs.cif"]]
   print(client.cost(structures))                 # how many credits this will take
   hrs = client.compute_many(structures, max_workers=4)

Pass ``raise_on_error=False`` to keep going when one structure fails; that entry then holds the error instead of a
Hamiltonian.

Using Hamiltonians you already have
-----------------------------------

A Material can also use a Hamiltonian from a file: a Tailwater ``.npz``, a tbmodels HDF5 file or a Wannier90
``_hr.dat``. This is useful for comparing with your own DFT Wannierization:

.. code-block:: python

   mat.load("dft/wannier90_hr.dat", which="dft")
   tw.plot_bands([mat.bands(which="raw"), mat.bands(which="dft")])

Material keeps several Hamiltonians side by side, each under a name (``which``). The predicted one is ``"raw"``;
corrections and fine-tuned versions are added under their own names, such as ``"long_range"``, ``"hubbard"`` and
``"finetuned"``.

Checking a structure first
--------------------------

Before you spend a credit, :meth:`Material.assess <tailwater.Material.assess>` reports what kind of system the
structure is (bulk, slab, wire, interface) and whether the long-range corrections in :doc:`guide_interfaces` are
likely to matter:

.. code-block:: python

   print(mat.assess()["headline"])
