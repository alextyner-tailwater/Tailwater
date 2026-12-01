API reference
=============

The complete reference for every public function and class, generated from the package itself. The chapters of
the :doc:`user guide <guide_hamiltonians>` show how they fit together.

Most work needs only ``import tailwater as tw``: the main classes and functions are available directly from the
package (``tw.Client``, ``tw.Material``, ``tw.band_structure``, ...). Specialized tools live in sub-modules such as
``tailwater.transport`` or ``tailwater.dielectric``.

.. toctree::
   :maxdepth: 1
   :caption: Getting Hamiltonians

   api/api
   api/material
   api/models
   api/structure
   api/client

.. toctree::
   :maxdepth: 1
   :caption: The Hamiltonian

   api/sparse
   api/hr
   api/orbitals
   api/hr_export

.. toctree::
   :maxdepth: 1
   :caption: Electronic structure

   api/bands
   api/masses
   api/fermi_surface
   api/fermi
   api/ldos
   api/cohp
   api/wannier_wizard
   api/surface_charge

.. toctree::
   :maxdepth: 1
   :caption: Supercells and interfaces

   api/finite
   api/long_range_auto
   api/long_range
   api/lineup

.. toctree::
   :maxdepth: 1
   :caption: Response and coupling

   api/transport
   api/negf
   api/dielectric
   api/phonons
   api/mlip
   api/eph
   api/hubbard
   api/hubbard_uv

.. toctree::
   :maxdepth: 1
   :caption: Fine-tuning

   api/dft
   api/finetune_heads

.. toctree::
   :maxdepth: 1
   :caption: Utilities

   api/results
   api/conventions
   api/constants
