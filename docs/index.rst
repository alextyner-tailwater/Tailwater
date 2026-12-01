Tailwater
=========

.. rst-class:: tw-lede

   Tailwater gives you a Wannier tight-binding Hamiltonian for any crystal structure in seconds, predicted by a
   machine-learned model trained on DFT. This Python package sends your structures to the Tailwater service and
   turns the Hamiltonians it returns into band structures, densities of states, transport, optical and dielectric
   response, phonon coupling and more, on your own computer.

.. code-block:: bash

   pip install tailwater

.. code-block:: python

   import tailwater as tw

   mat = tw.Material.from_file("Si.cif", client=tw.Client())
   mat.compute()                        # one call to the Tailwater service
   mat.bands(project="element").plot()  # fat bands along the automatic path
   mat.dos(mesh=16).plot()              # density of states

New to Tailwater? Start with :doc:`installation`, then work through :doc:`quickstart`. It takes about ten minutes.

What you can do
---------------

.. raw:: html

   <div class="tw-cards">
     <div class="tw-card"><h4><a href="guide_hamiltonians.html">Get Hamiltonians</a></h4>
       <p>Send structures to the service, reuse results without spending credits, compare models.</p></div>
     <div class="tw-card"><h4><a href="guide_electronic_structure.html">Electronic structure</a></h4>
       <p>Band structures, projected DOS, effective masses, Fermi surfaces and bonding analysis.</p></div>
     <div class="tw-card"><h4><a href="guide_surfaces.html">Surfaces</a></h4>
       <p>Surface spectral functions, surface states and Fermi-arc maps for any (hkl) facet.</p></div>
     <div class="tw-card"><h4><a href="guide_supercells.html">Supercells and defects</a></h4>
       <p>Slabs, wires, vacancies, substitutions and disorder, built from the bulk Hamiltonian.</p></div>
     <div class="tw-card"><h4><a href="guide_interfaces.html">Interfaces</a></h4>
       <p>Band alignment, interface dipoles and polar fields in heterostructures.</p></div>
     <div class="tw-card"><h4><a href="guide_transport.html">Transport</a></h4>
       <p>Conductivity, Hall and spin-Hall response, and ballistic quantum transport through devices.</p></div>
     <div class="tw-card"><h4><a href="guide_optics_dielectric.html">Optics and dielectrics</a></h4>
       <p>Optical conductivity, dielectric functions, Born effective charges and static permittivity.</p></div>
     <div class="tw-card"><h4><a href="guide_phonons_eph.html">Phonons and electron–phonon</a></h4>
       <p>Phonons from machine-learned potentials, coupling strength, Tc and resistivity.</p></div>
     <div class="tw-card"><h4><a href="guide_hubbard.html">Correlated materials</a></h4>
       <p>Static Hubbard U and U + V corrections for transition-metal compounds.</p></div>
     <div class="tw-card"><h4><a href="guide_finetuning.html">Fine-tuning</a></h4>
       <p>Fit the model to your own DFT results, or to an energy window of interest.</p></div>
     <div class="tw-card"><h4><a href="exporting_models.html">Export</a></h4>
       <p>Write Wannier90, tbmodels, PythTB, Kwant and pybinding models.</p></div>
     <div class="tw-card"><h4><a href="desktop_app_equivalents.html">Desktop app</a></h4>
       <p>Find the Python equivalent of every tab in the Tailwater desktop app.</p></div>
   </div>

How it works
------------

Tailwater has two parts:

- **The Tailwater service** predicts the Hamiltonian. You send a structure; it returns the Hamiltonian in a
  localized orbital basis (s, p and d orbitals on every atom, with spin–orbit coupling included). Each prediction
  uses one credit from your account.
- **This package** does everything else locally: it reads the Hamiltonian and computes the properties you need.
  It keeps a cache of every Hamiltonian you have computed, so re-running an analysis never spends credits twice.

The energy zero of every Hamiltonian is the Fermi level for metals and the top of the valence band for
semiconductors and insulators, so results from different materials line up without extra steps. See
:doc:`concepts` for the details.


.. toctree::
   :maxdepth: 2
   :caption: Getting started
   :hidden:

   installation
   account
   quickstart
   concepts

.. toctree::
   :maxdepth: 2
   :caption: User guide
   :hidden:

   guide_hamiltonians
   guide_electronic_structure
   guide_surfaces
   guide_supercells
   guide_interfaces
   guide_transport
   guide_optics_dielectric
   guide_phonons_eph
   guide_hubbard
   guide_finetuning
   exporting_models
   desktop_app_equivalents
   performance
   examples

.. toctree::
   :maxdepth: 2
   :caption: Reference
   :hidden:

   reference_api
   conventions
   references
   glossary
   troubleshooting

.. toctree::
   :maxdepth: 1
   :caption: Release notes
   :hidden:

   changelog
