Orbital selection
=================

Select a reduced orbital sub-block of a full-projection Hamiltonian — the
client side of the reduced-projection fine-tuning workflow.

The backbone always runs with the **full** per-element projection, so a head
fine-tuned on reduced-projection Wannier data is still trained on
full-projection features; the reduction is an orbital *selection* applied at
assembly time. Selecting the same sub-block from the returned H(R) reproduces
the reduced assembly bit-for-bit (verified at 0.000 meV).

Basis widths
------------

The slot table covers both bases: ``s`` (2 channels at 0), ``p`` (6 at 2),
``d`` (10 at 8) — the legacy 18 — plus the V4 additions ``s2`` (2 at 18) and
``p2`` (6 at 20), also spelled ``s'`` / ``p'``. The V4 model serves 26 slots for
its danger elements and 18 for everything else.

When you have the response ``meta.json``, pass
``active_projections=meta["active_projections"]``: that is the server's own
record of which slots it served, so nothing has to be inferred.

.. note::

   A restricted model is a **naive slice** — it drops the hybridisation between
   the orbitals you keep and the ones you remove, so its bands are not the
   bands of the full model. For a small model that still reproduces the bands in
   an energy window, use :func:`~tailwater.subspace_projection` instead.

   A restricted (downfolded) model also no longer spans all valence electrons,
   so :func:`~tailwater.fermi_from_Hk` must be called with an explicit
   ``n_occ=``.

.. autofunction:: tailwater.restrict_orbitals

.. autofunction:: tailwater.model_projections

.. autofunction:: tailwater.default_projections_for_element

.. autofunction:: tailwater.projections_from_win

.. autofunction:: tailwater.set_head_projections

.. autofunction:: tailwater.get_head_projections
