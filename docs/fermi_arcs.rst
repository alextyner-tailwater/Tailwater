Fermi arcs and 2D surface spectral maps
========================================

:class:`~tailwater.FermiArcMap` computes the surface spectral
function on a **2D slice of the surface Brillouin zone at a single
energy**. The classic use is mapping out Fermi arcs on a topological
semimetal — open contours that connect surface projections of bulk
Weyl/Dirac nodes — but the same calculator is just as useful for any
constant-energy surface plot: e.g. checking topological-surface-state
warping at the band edge of a TI like Bi\ :sub:`2`\ Se\ :sub:`3`.

It uses the same Lopez-Sancho machinery as
:class:`~tailwater.SurfaceGreensFunction`, just laid out over a 2D
(``k_x``, ``k_y``) grid instead of a 1D k-path × energy axis.


When to use ``FermiArcMap`` vs ``SurfaceGreensFunction``
--------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - You want…
     - Use
   * - "What does the surface spectrum look like along Γ–M–K, over
       a window of energies?"
     - :class:`~tailwater.SurfaceGreensFunction` — 1D k-path × Nw
       energies.
   * - "What does the surface look like at exactly E = E\ :sub:`F`
       (or any single energy)?"
     - :class:`~tailwater.FermiArcMap` — 2D k-grid at 1 energy.

Both calculators produce identical surface spectral densities for
the (k, w) values they share — they're just different slices.


Quick start
-----------

For a slab with the surface normal along the c-axis:

.. code-block:: python

    import numpy as np
    from tailwater import FermiArcMap

    # The sparse .npz the API returns works directly — no conversion, no slab.
    arc = FermiArcMap(
        "wannier90_hr.npz",
        surface=np.eye(3),      # 3x3 basis change — see "Choosing surface" below
        energy=0.0,             # 1 eV from E_F, or wherever the arcs live
        Nx=40, Ny=40,           # k-grid resolution
        thickness=6,            # number of unit cells in the slab
        NN=30,                  # MAX Lopez-Sancho iterations; exits when converged
        eps=0.005,              # imaginary broadening, eV
        device="cpu",
        n_jobs=-1,              # parallelize the (Nx*Ny) k-grid over CPU cores
    ).run()

    arc.figure_top.savefig("arc_top.png")                  # raw map
    arc.figure_top_interpolated.savefig("arc_top_interp.png")  # smoothed
    np.savez("arc.npz", **arc.as_dict())                   # raw arrays


What you get back
-----------------

``FermiArcMap.run()`` returns a :class:`~tailwater.FermiArcMapResult`
dataclass with **four matplotlib figures** plus the raw arrays:

================================  =====================================================
Attribute                         What it shows
================================  =====================================================
``figure_top``                    Raw spectral density of the **top** surface on the
                                  fractional ``(k_x, k_y)`` grid.
``figure_bottom``                 Same for the **bottom** surface.
``figure_top_interpolated``       Top-surface map plotted in the **surface-BZ plane**
                                  with ``scipy.griddata`` smoothing. This is the one to
                                  put in a paper.
``figure_bottom_interpolated``    Same for the bottom surface.
``spectral_top``                  ``(Nx, Ny)`` numpy array of the raw spectral density.
``spectral_bottom``               Same for the bottom.
``kx_grid``, ``ky_grid``          ``(Nx,)`` / ``(Ny,)`` fractional k-grids.
``pos_x``, ``pos_y``              ``(Nx*Ny,)`` in-plane k-coordinates for each grid
                                  point — used by the interpolated figures. These are
                                  the projection onto an orthonormal basis of the plane
                                  spanned by **b**\ :sub:`1`, **b**\ :sub:`2`, not the
                                  Cartesian x/y of **k**: those two planes differ unless
                                  **a**\ :sub:`3` is perpendicular to the surface, and
                                  for an fcc primitive cell the Cartesian projection
                                  collapses the whole grid onto a line.
================================  =====================================================

Use the raw figures for quick checks; use the interpolated ones for
publication-quality output. Both come "for free" out of one
``.run()``.


Choosing the energy
-------------------

The ``energy`` argument sets where the constant-energy cut lives, in
the model's energy zero (typically ``E_F = 0`` for Tailwater-trained
hr-models). For semiconductors / insulators it's natural to align
the VBM to zero first with :func:`~tailwater.align_to_vbm` (see
:doc:`fermi_alignment`) and then pick a small offset:

.. code-block:: python

    from tailwater import align_to_vbm
    model = align_to_vbm(model)        # VBM is now exactly 0

    # 50 meV above the VBM — well inside any conduction-band activity
    arc = FermiArcMap(model, surface=np.eye(3),
                      energy=0.050, Nx=60, Ny=60, n_jobs=-1).run()

For Weyl/Dirac semimetals where the arcs are at the chemical
potential, ``energy=0.0`` is usually correct.


Choosing the surface
--------------------

The ``surface`` argument is a ``3×3`` matrix whose rows give the new
basis vectors in terms of the original lattice. The slab is then
periodic along rows 0 and 1, terminated along row 2. The default
``np.eye(3)`` keeps the c-axis as the surface normal — correct for
hexagonal Bi\ :sub:`2`\ Se\ :sub:`3` 0001, MoS\ :sub:`2` 0001, etc.

For a (1, 1, 1) cubic surface (e.g. TaAs along [111]):

.. code-block:: python

    # Surface basis: u, v in the surface plane; w along the [111] normal
    surface_111 = np.array([
        [ 1,  -1,   0],
        [ 1,   1,  -2],
        [ 1,   1,   1],
    ], dtype=float)

    arc = FermiArcMap(model, surface=surface_111,
                      energy=0.0, Nx=60, Ny=60, n_jobs=-1).run()

The library re-orients the model internally; you don't need to
hand-build a slab.


Performance tips
----------------

Always set ``n_jobs=-1``. The 2D k-grid has ``Nx * Ny`` independent
Lopez-Sancho recursions — perfectly parallel. See :doc:`performance`
for the full story; for a typical ``Nx=Ny=40`` grid the speedup is
4–8× on a desktop CPU.

``thickness`` is a minimum, not a fixed value. Six is enough: the principal
layer is two unit cells, and the recursion needs an on-site block (cells 2–3)
plus a coupling block (cells 4–5). Anything larger works and returns
**bit-identical** numbers, because those blocks come from the slab interior and
do not depend on how much slab sits behind them — so there is nothing to
converge here, and no reason to pay for a thicker one. Below six now raises.

(Before 0.11.0 the coupling block was sliced as ``Ham[2*nw:4*nw, 4*nw:]``, which
is only square at exactly six layers, so ``thickness=7``/``8``/``10`` raised a
tensor-size error from inside the recursion. Fixed.)

The 2-cell principal layer does carry a real assumption: Lopez-Sancho is exact
only when nothing hops past the **adjacent** principal layer. If your model
reaches three or more cells along the surface normal, those terms are dropped
and you get a warning saying so. An fcc Cu cell does this, at about 0.5% of the
largest matrix element.

If you hit a memory error, lower ``chunk_size`` (default ``128``) — that
controls how many k-grid points share a batched LAPACK call at a time.
``chunk_size=32`` is a safe fallback.


End-to-end example: Bi\ :sub:`2`\ Se\ :sub:`3` Dirac cone at the VBM
--------------------------------------------------------------------

Get a hr-model from the API and map the surface spectral function 30 meV above
the VBM — where the Bi-Se topological surface state has visible hexagonal
warping. Gapped output is already VBM-referenced, so no re-anchoring is needed:

.. code-block:: python

    import numpy as np
    from pymatgen.core import Structure
    from tailwater import tw_api_call, as_tbmodels, FermiArcMap

    structure = Structure.from_file("Bi2Se3.cif")
    paths = tw_api_call(structure, "user", "pw", "./out", "Bi2Se3")

    # `paths["hdf5"]` only exists for small systems; as_tbmodels reads the
    # sparse .npz that always comes back. The output is already VBM-referenced.
    model = as_tbmodels(paths["npz"])

    arc = FermiArcMap(
        model, surface=np.eye(3),
        energy=0.030,                   # 30 meV above VBM
        Nx=60, Ny=60,
        thickness=6, NN=8, eps=0.003,   # thickness must be 6 (see the note below)
        n_jobs=-1,
    ).run()

    arc.figure_top_interpolated.savefig("Bi2Se3_arc.png", dpi=200)
    np.savez("Bi2Se3_arc.npz", **arc.as_dict())


API reference
-------------

.. autoclass:: tailwater.wannier_wizard.FermiArcMap
   :members:
   :no-index:

.. autoclass:: tailwater.wannier_wizard.FermiArcMapResult
   :members:
   :no-index:
