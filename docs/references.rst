References
==========

Many Tailwater calculations run through established open-source codes or follow published methods. If you publish
results obtained with Tailwater, please cite Tailwater together with the codes and methods your calculation used.
Each chapter of the user guide has a **Please cite** box naming the entries that apply; they are collected here.

When you cite Tailwater, give the package version (``tw.__version__``) and the model you used
(``tw.Client().model``), so others can reproduce your results.

Background
----------

.. _ref-marzari2012:

**Maximally localized Wannier functions.** N. Marzari, A. A. Mostofi, J. R. Yates, I. Souza and D. Vanderbilt,
"Maximally localized Wannier functions: Theory and applications", *Rev. Mod. Phys.* **84**, 1419 (2012).

Structures and symmetry
-----------------------

.. _ref-pymatgen:

**pymatgen.** S. P. Ong, W. D. Richards, A. Jain, G. Hautier, M. Kocher, S. Cholia, D. Gunter, V. L. Chevrier,
K. A. Persson and G. Ceder, "Python Materials Genomics (pymatgen): A robust, open-source python library for materials
analysis", *Comput. Mater. Sci.* **68**, 314 (2013).

.. _ref-ase:

**ASE.** A. H. Larsen *et al.*, "The atomic simulation environment — a Python library for working with atoms",
*J. Phys.: Condens. Matter* **29**, 273002 (2017).

.. _ref-spglib:

**spglib.** A. Togo, K. Shinohara and I. Tanaka, "Spglib: a software library for crystal symmetry search",
*Sci. Technol. Adv. Mater.: Methods* **4**, 2384822 (2024).

.. _ref-seekpath:

**SeeK-path (high-symmetry k-paths).** Y. Hinuma, G. Pizzi, Y. Kumagai, F. Oba and I. Tanaka, "Band structure diagram
paths based on crystallography", *Comput. Mater. Sci.* **128**, 140 (2017).

Tight-binding and Wannier codes
-------------------------------

.. _ref-wannier90:

**Wannier90.** G. Pizzi *et al.*, "Wannier90 as a community code: new features and applications",
*J. Phys.: Condens. Matter* **32**, 165902 (2020).

.. _ref-tbmodels:

**TBmodels.** D. Gresch, Q. Wu, G. W. Winkler, R. Häuselmann, M. Troyer and A. A. Soluyanov, "Automated construction of
symmetrized Wannier-like tight-binding models from ab initio calculations", *Phys. Rev. Materials* **2**, 103805
(2018).

.. _ref-wannierberri:

**WannierBerri.** S. S. Tsirkin, "High performance Wannier interpolation of Berry curvature and related quantities
with WannierBerri code", *npj Comput. Mater.* **7**, 33 (2021).

.. _ref-pythtb:

**PythTB.** S. Coh and D. Vanderbilt, *Python Tight Binding (PythTB)*, https://www.physics.rutgers.edu/pythtb/.

.. _ref-pybinding:

**pybinding.** D. Moldovan, M. Anđelković and F. M. Peeters, *pybinding: a Python package for tight-binding
calculations*, Zenodo, https://doi.org/10.5281/zenodo.4010216.

Quantum transport
-----------------

.. _ref-kwant:

**Kwant.** C. W. Groth, M. Wimmer, A. R. Akhmerov and X. Waintal, "Kwant: a software package for quantum transport",
*New J. Phys.* **16**, 063065 (2014).

.. _ref-quatrex:

**QuaTrEx and qttools.** The QuaTrEx quantum-transport package (ETH Zürich, Integrated Systems Laboratory),
https://github.com/quatrex/quatrex. Please follow the citation guidance in its repository.

.. _ref-beyn:

**Beyn contour method** (QuaTrEx boundary conditions for large leads). W.-J. Beyn, "An integral method for solving
nonlinear eigenvalue problems", *Linear Algebra Appl.* **436**, 3839 (2012).

.. _ref-caroli:

**Caroli formula for the transmission.** C. Caroli, R. Combescot, P. Nozières and D. Saint-James, "Direct calculation
of the tunneling current", *J. Phys. C: Solid State Phys.* **4**, 916 (1971).

.. _ref-lopezsancho:

**Surface Green's function (decimation).** M. P. López Sancho, J. M. López Sancho, J. M. L. Sancho and J. Rubio,
"Highly convergent schemes for the calculation of bulk and surface Green functions", *J. Phys. F: Met. Phys.* **15**,
851 (1985).

Numerical methods
-----------------

.. _ref-tetrahedron:

**Tetrahedron method.** P. E. Blöchl, O. Jepsen and O. K. Andersen, "Improved tetrahedron method for Brillouin-zone
integrations", *Phys. Rev. B* **49**, 16223 (1994).

.. _ref-kpm:

**Kernel polynomial method.** A. Weiße, G. Wellein, A. Alvermann and H. Fehske, "The kernel polynomial method",
*Rev. Mod. Phys.* **78**, 275 (2006).

.. _ref-cohp:

**Crystal orbital Hamilton populations (COHP).** R. Dronskowski and P. E. Blöchl, "Crystal orbital Hamilton
populations (COHP): energy-resolved visualization of chemical bonding in solids based on density-functional
calculations", *J. Phys. Chem.* **97**, 8617 (1993).

Dielectric response
-------------------

.. _ref-kingsmith:

**Berry-phase polarization (Born effective charges).** R. D. King-Smith and D. Vanderbilt, "Theory of polarization of
crystalline solids", *Phys. Rev. B* **47**, 1651 (1993).

.. _ref-kita:

**Interface dipoles at oxide contacts.** K. Kita and A. Toriumi, "Origin of electric dipoles formed at high-k/SiO₂
interface", *Appl. Phys. Lett.* **94**, 132902 (2009).

Phonons and interatomic potentials
----------------------------------

.. _ref-phonopy:

**phonopy.** A. Togo, L. Chaput, T. Tadano and I. Tanaka, "Implementation strategies in phonopy and phono3py",
*J. Phys.: Condens. Matter* **35**, 353001 (2023); A. Togo, "First-principles phonon calculations with phonopy and
phono3py", *J. Phys. Soc. Jpn.* **92**, 012001 (2023).

.. _ref-mace:

**MACE.** I. Batatia, D. P. Kovács, G. N. C. Simm, C. Ortner and G. Csányi, "MACE: Higher order equivariant message
passing neural networks for fast and accurate force fields", *Adv. Neural Inf. Process. Syst.* **35** (2022).

.. _ref-mace-mh1:

**MACE-MH-1 foundation model.** The MACE foundation models, https://github.com/ACEsuit/mace-foundations. Please cite
the model as described there, together with :ref:`MACE <ref-mace>`. MACE-MH-1 is released under the `Academic Software
License <https://github.com/gabor1/ASL>`_, for non-commercial academic research only (:ref:`details <mace-mh1-licence>`).

.. _ref-r2scan:

**r²SCAN** (the level of theory of the ``matpes_r2scan`` head). J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew and
J. Sun, "Accurate and numerically efficient r²SCAN meta-generalized gradient approximation", *J. Phys. Chem. Lett.*
**11**, 8208 (2020).

Electron–phonon coupling and superconductivity
----------------------------------------------

.. _ref-mcmillan:

**McMillan.** W. L. McMillan, "Transition temperature of strong-coupled superconductors", *Phys. Rev.* **167**, 331
(1968).

.. _ref-allendynes:

**Allen–Dynes formula for Tc.** P. B. Allen and R. C. Dynes, "Transition temperature of strong-coupled
superconductors reanalyzed", *Phys. Rev. B* **12**, 905 (1975).

Hubbard corrections
-------------------

.. _ref-dudarev:

**Hubbard U (Dudarev form).** S. L. Dudarev, G. A. Botton, S. Y. Savrasov, C. J. Humphreys and A. P. Sutton,
"Electron-energy-loss spectra and the structural stability of nickel oxide: An LSDA+U study", *Phys. Rev. B* **57**,
1505 (1998).

.. _ref-campo:

**Hubbard U + V.** V. L. Campo Jr and M. Cococcioni, "Extended DFT + U + V method with on-site and inter-site electronic
interactions", *J. Phys.: Condens. Matter* **22**, 055602 (2010).

DFT codes (for fine-tuning targets)
-----------------------------------

.. _ref-qe:

**Quantum ESPRESSO.** P. Giannozzi *et al.*, "QUANTUM ESPRESSO: a modular and open-source software project for quantum
simulations of materials", *J. Phys.: Condens. Matter* **21**, 395502 (2009); P. Giannozzi *et al.*, "Advanced
capabilities for materials modelling with Quantum ESPRESSO", *J. Phys.: Condens. Matter* **29**, 465901 (2017).

.. _ref-vasp:

**VASP.** G. Kresse and J. Furthmüller, "Efficient iterative schemes for ab initio total-energy calculations using a
plane-wave basis set", *Phys. Rev. B* **54**, 11169 (1996).
