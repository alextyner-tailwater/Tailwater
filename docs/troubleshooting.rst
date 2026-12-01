Troubleshooting and FAQ
=======================

Account and service
-------------------

**"401" or "the API refused the username/password".**
Your credentials are wrong or have changed. Save them again with ``tw.Client.save_credentials(...)``, or check the
``TAILWATER_USER`` and ``TAILWATER_PASSWORD`` environment variables, which take precedence over the saved file.

**"402" or "out of credits".**
Your balance is empty. ``tw.Client().credits()`` shows it; contact the Tailwater team to add credits.

**A large structure times out.**
The client already waits longer for large cells. If it still times out, raise ``Client(timeout=...)`` (seconds). For
very large systems, compute a smaller cell and build the large one with :doc:`guide_supercells`.

**Will re-running my script use credits again?**
No. Hamiltonians are cached by structure and settings. Only a new structure, or a new setting (model,
``hop_threshold``, fine-tuned model), needs a new call.

Results
-------

**My metal's band structure is not at the Fermi level / my semiconductor's gap is not at zero.**
Check that you have not shifted the energies yourself. The service sets the zero (Fermi level for metals, valence-band
maximum for gapped systems) and every analysis keeps it.

**The DOS counts more electrons than I expect.**
The basis includes some semicore states, which are counted too. Copper, for example, has 19 states below its Fermi
level (3s, 3p, 3d and 4s), not 11.

**The bands look folded.**
Your structure file is a supercell or a conventional cell. Tailwater uses the cell exactly as given; give the
primitive cell for unfolded bands.

**A cubic crystal gives an anisotropic dielectric tensor or conductivity.**
The k-grid is too coarse, especially for small-gap materials. Increase ``nk`` until the tensor is isotropic.

**The DOS has spikes or gaps that should not be there.**
Use the tetrahedron method (the default for :meth:`Material.dos <tailwater.Material.dos>`) or a denser mesh. Gaussian
smearing needs a mesh fine enough for its width.

**Electron–phonon or Born-charge runs refuse my Hamiltonian.**
They need the uncut Hamiltonian: ``tw.Client(hop_threshold=-1.0)``.

**The Hubbard calculation reports "not converged".**
Increase ``maxiter``, use a denser ``mesh``, or start from a magnetic seed (``seed="ferro"``). No corrected
Hamiltonian is produced until it converges.

Installation
------------

**"No module named wannierberri / phonopy / kwant".**
Install the matching optional feature: ``pip install "tailwater[wb]"``, ``"tailwater[phonons]"``, or Kwant from
conda-forge. See :doc:`installation`.

**torch_scatter fails to import.**
Install ``pip install "tailwater[scatter]"``, or the build of ``torch-scatter`` that matches your PyTorch version.

**QuaTrEx is not found.**
The QuaTrEx engine for quantum transport is installed separately. The default kwant engine gives the same results.

Getting help
------------

Contact the Tailwater team with the version (``tw.__version__``), the structure file and the full error message.
