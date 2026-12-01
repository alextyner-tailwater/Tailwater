Fermi level and filling
=======================

Electron counting and energy referencing. Where
:func:`~tailwater.compute_band_edges` reads the two states bracketing the
current zero, these functions work from a **filling** — the band-index
boundary — which is the definition that stays correct no matter where the zero
sits.

Served output is VBM-referenced for gapped systems and E_F-referenced for
metals; the response ``meta.json`` states which. Read it rather than inferring
the convention from the spectrum.

.. note::

   ``n_occ = sum(z_valence)`` is right only when the Wannier model spans the
   whole valence manifold. For a downfolded or reduced-projection model, pass
   ``n_occ=`` explicitly — :func:`~tailwater.occupied_from_target` and
   :meth:`~tailwater.Occupancy.extrapolate` are the supported way to derive it.

   These are spinful SOC models: each Wannier slot holds one electron, so
   ``spinful=True`` (the default) means ``n_occ = n_elec``. Do not apply a
   factor of 2.

.. autofunction:: tailwater.fermi_from_Hk

.. autoclass:: tailwater.FermiResult
   :members:

.. autofunction:: tailwater.occupied_from_target

.. autoclass:: tailwater.Occupancy
   :members:

.. autofunction:: tailwater.zval_table_from_pseudo

.. autofunction:: tailwater.count_valence_electrons
