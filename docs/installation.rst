Installation
============

Tailwater runs on Python 3.9 to 3.12 on macOS, Linux and Windows.

Install the package
-------------------

.. code-block:: bash

   pip install tailwater

This installs everything you need to request Hamiltonians and to compute band structures, densities of states,
Fermi surfaces, effective masses, surface spectra, supercells and the long-range correction.

We recommend a fresh virtual environment (``python -m venv``) or conda environment, so Tailwater's dependencies do
not clash with other scientific software you use.

Optional features
-----------------

Some features rely on larger scientific packages. Install them only if you need them:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Install command
     - Adds
   * - ``pip install "tailwater[wb]"``
     - Transport and optics with WannierBerri: conductivity, Hall and spin-Hall response, optical conductivity,
       the high-frequency dielectric constant.
   * - ``pip install "tailwater[phonons]"``
     - Phonons, electron–phonon coupling and Born effective charges (phonopy and spglib).
   * - ``pip install "tailwater[mace]"``
     - The MACE software for machine-learned interatomic potentials, used for phonons and relaxation. Any ASE
       calculator also works. The models have their own licences: MACE-MH-1 is for non-commercial academic research
       only (:ref:`details <mace-mh1-licence>`).
   * - ``pip install "tailwater[negf]"``
     - Kwant, for quantum transport through devices. Kwant installs more easily from conda-forge (below).
   * - ``pip install "tailwater[seekpath]"``
     - Automatic high-symmetry k-paths for the classic ``BandStructure`` calculator.
   * - ``pip install "tailwater[all]"``
     - WannierBerri, phonopy and seekpath together. MACE and Kwant are installed separately.

Some libraries are best installed on their own:

.. code-block:: bash

   conda install -c conda-forge kwant    # quantum transport and Kwant export
   pip install pythtb                    # PythTB export
   pip install pybinding-dev             # pybinding export

Fine-tuning and subspace projection use PyTorch, which is installed with the package. If ``torch_scatter`` fails to
import on your platform, install ``pip install "tailwater[scatter]"``.

Check the installation
----------------------

.. code-block:: python

   import tailwater as tw
   print(tw.__version__)
   print([m.display for m in tw.list_models()])

You should see the version number and the list of available models. Next, set up your account: :doc:`account`.

Upgrading
---------

.. code-block:: bash

   pip install --upgrade tailwater

Your saved credentials and cached Hamiltonians are kept when you upgrade. The :doc:`changelog` lists what changed
in each release.
