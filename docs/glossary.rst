Glossary
========

.. glossary::
   :sorted:

   Hamiltonian
      Here, the tight-binding Hamiltonian :math:`H(\mathbf{R})`: matrix elements between localized orbitals in one
      cell and the cells around it. Tailwater predicts it for any structure. See :doc:`concepts`.

   Wannier functions
      Localized orbitals built from DFT Bloch states. Tailwater's Hamiltonians are expressed in a basis of this kind,
      so they can be compared with Wannier90 results.

   Basis
      The set of orbitals on each atom (s, p, d, and s′, p′ for some elements), each with spin up and down.

   s′ and p′
      Extra s and p shells on some elements. For Cu-type elements they are the valence 4s and 4p; for Mo-type
      elements among metals, s′ is the valence s while the plain s is a deeper state.

   Energy zero
      The reference energy of every Hamiltonian: the Fermi level for metals, the valence-band maximum for gapped
      systems.

   Credit
      The unit of use of the Tailwater service. One Hamiltonian costs one credit; cached results cost nothing.

   Cache
      The local store of Hamiltonians you have computed, keyed by structure and settings.

   Uncut Hamiltonian
      A Hamiltonian that keeps every matrix element. By default the service drops elements below 0.01 eV;
      ``hop_threshold=-1.0`` keeps them all. Needed for electron–phonon coupling and Born charges.

   Long-range correction
      Energy shifts that account for electrostatics beyond each atom's neighbourhood: a band alignment built into
      every Hamiltonian, plus optional interface-dipole and polar-field steps. See :doc:`guide_interfaces`.

   Fat bands
      A band structure coloured by orbital or element character.

   Tetrahedron method
      A Brillouin-zone integration scheme that gives an accurate DOS without artificial broadening.

   KPM
      The kernel polynomial method: computes spectra from Chebyshev moments of the sparse Hamiltonian, which makes very
      large cells practical.

   Principal layer
      The slice of crystal used as the repeating unit in surface and device calculations, thick enough that hoppings
      reach only the neighbouring slice.

   NEGF
      Non-equilibrium Green's functions: the method behind the quantum-transport calculations.

   Subspace projection
      Fine-tuning the model's output layer so that one material's bands in an energy window are reproduced closely.

   Fine-tuning
      Adapting the model's output layer to your own targets (DFT Hamiltonians or eigenvalues). The result is applied
      by the service.

   MLIP
      Machine-learned interatomic potential, used for phonons and relaxation. Each potential has its own licence;
      see the :ref:`note on MACE-MH-1 <mace-mh1-licence>`.

   SCPH
      Self-consistent phonons: renormalizes soft vibrational modes at finite temperature.

   Born effective charge
      The polarization created when an atom moves; sets the coupling of polar phonons to electric fields.
