Surfaces
========

Surface states, surface-projected spectra and Fermi-arc maps for any crystal facet, computed from the bulk
Hamiltonian. The surface is modelled as a semi-infinite crystal, so there is no slab to build and no extra call to
the service.

Choosing a facet
----------------

Give the facet as Miller indices. By default they refer to the **conventional** cell of the crystal (the setting used
in most papers), and Tailwater converts them to your input cell. Use ``setting="primitive"`` when your indices refer
to the cell you supplied.

:func:`tailwater.surface_frame` shows the surface cell and the automatic path through the surface Brillouin zone
before you compute anything:

.. code-block:: python

   frame = tw.surface_frame(mat.structure, (0, 0, 1))
   print(frame["matrix"])          # surface cell in units of the input cell
   print([p["label"] for p in frame["path"]])

Surface spectral function
-------------------------

The surface Green's function method gives the spectral function of the top and bottom surfaces along the automatic
surface path:

.. code-block:: python

   import numpy as np

   res = mat.surface((0, 0, 1), method="gf", energies=np.linspace(-2, 2, 201))
   res.figure_top.savefig("surface_top.png")
   res.figure_bottom.savefig("surface_bottom.png")

Bright features that do not appear in the bulk bands are surface states.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Effect
   * - ``energies``
     - The energy grid (eV).
   * - ``N_path``
     - Number of k-points along the path (default 101).
   * - ``thickness``
     - Number of bulk cells in each principal layer. Increase it if the Hamiltonian has long-range hoppings
       (default 6).
   * - ``eps``
     - Broadening (eV, default 0.005).
   * - ``n_jobs=-1``
     - Spread the k-points over all CPU cores; usually 3 to 10 times faster.

For large cells, ``method="kpm"`` computes the surface density of states of a finite slab of ``LZ`` cells with the
kernel polynomial method, using ``energies=(emin, emax)``.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`López Sancho et al. 1985 <ref-lopezsancho>`
   - :ref:`Weiße et al. 2006 <ref-kpm>`

   The surface Green's function, or the kernel polynomial method with ``method="kpm"``.

Fermi-arc maps
--------------

A Fermi-arc map is the surface spectral function on a 2D grid of the surface Brillouin zone at one energy. It shows
Fermi arcs of Weyl semimetals and the surface Fermi contours of topological insulators:

.. code-block:: python

   arc = mat.surface((0, 0, 1), method="arc", energy=0.0, Nx=101, Ny=101, device="cpu")
   arc.figure_top.savefig("arcs_top.png")

``Nx`` and ``Ny`` set the grid. ``device="cuda"`` runs on an NVIDIA GPU when one is available; on other machines use
``"cpu"``.

.. admonition:: Please cite
   :class: tw-cite

   - :ref:`López Sancho et al. 1985 <ref-lopezsancho>`

Working directly with the calculators
-------------------------------------

``mat.surface`` wraps three calculators, which you can also call yourself for full control over the surface cell
and the k-path: :class:`~tailwater.SurfaceGreensFunction`, :class:`~tailwater.SurfaceSpectralDensity` and
:class:`~tailwater.FermiArcMap`. Each takes a Hamiltonian (or a file path), a 3 × 3 surface matrix whose third row is
the surface normal direction, and the k-points, and returns a result from ``.run()``.

.. code-block:: python

   res = tw.SurfaceGreensFunction(
       mat.hr, surface=np.eye(3),
       energies=np.linspace(-1, 1, 201),
       k_path=[[0, 0.5, 0], [0, 0, 0], [1/3, 1/3, 0]],
       k_labels=["M", "Γ", "K"],
       n_jobs=-1,
   ).run()
