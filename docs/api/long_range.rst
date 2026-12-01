Long-range corrections
======================

A Tailwater Hamiltonian is *local*: every matrix element is predicted from the atomic
environment within a few angstrom. Two kinds of long-range electrostatics are therefore
missing from it:

* **band alignment across interfaces** — each layer sits near its own energy zero, so band
  offsets come out compressed;
* **polarization fields** — a polar layer (wurtzite along *c*, a polar surface, a polar
  interface) carries bound charges whose field the model cannot see, so its bands come out
  flat where they should tilt, and a polar surface that should metallise stays insulating.

:func:`~tailwater.long_range` inspects a structure, decides which corrections it needs and
applies them. Nothing external enters: no DFT offsets, no dielectric constants, no bulk
references.

.. code-block:: python

    from tailwater import SparseHR, long_range
    from ase.io import read

    hr = SparseHR.load("wannier90_hr.npz")
    atoms = read("structure.cif")

    res = long_range(hr, atoms)          # decides what is needed
    print(res.summary())                 # what was applied, and why
    res.hr                               # corrected SparseHR: bands, DOS, LDOS, NEGF
    res.plot_map()                       # LDOS along the stacking axis
    res.save("long_range_out")           # report (JSON), corrected H(R), figure

What it decides
---------------

1. **Geometry.** Lattice directions padded with at least ``vacuum_min`` of vacuum make the
   structure a *bulk* crystal (none), a *slab* (one), a *wire* (two) or a *particle* (three).
   Material layers stacked along one lattice vector make it *planar* (slab or superlattice).
2. **Alignment** — when there are two or more material domains (automatic chemistry, or your
   ``labels``): the screened charge-neutrality lineup
   (:class:`~tailwater.lineup.ZeroFieldLineup`, ``steps="neutrality"``), see
   :doc:`lineup`. In a planar stack every boundary plane between two layers is one interface. All
   contacts on it count, even a single bond per cell (a thin wurtzite stack in a 1×1 cell), and the
   disconnected contact patches of a rough, weakly bonded or incommensurate boundary are merged
   rather than treated as interfaces of their own (``stack_axis`` and ``plane_tol`` of
   :class:`~tailwater.lineup.ZeroFieldLineup`; ``lineup_opts=dict(min_interface_bonds=2)`` restores
   the stricter per-patch count).
3. **Polarization** — for planar geometries, when a layer boundary carries a significant bound
   charge: the field, solved self-consistently (below).

.. list-table:: Typical outcomes
   :header-rows: 1

   * - structure
     - applied
   * - bulk crystal
     - nothing
   * - non-polar heterostructure (Si/SiO\ :sub:`2`/HfO\ :sub:`2`/Ru, rock-salt (001) stacks)
     - alignment only — identical to :class:`~tailwater.lineup.ZeroFieldLineup`
   * - polar slab (ZnO(0001), wurtzite nitrides along *c*)
     - polar field, with surface metallisation when the field would close the gap
   * - polar superlattice / heterostructure (wurtzite/zincblende, GaN/AlN along *c*)
     - alignment + polar field (sawtooth)
   * - wire or particle
     - alignment; polar fields are not evaluated (flagged)

Polarization, from the model's own charges
------------------------------------------

The Tailwater basis is orthogonal and every orbital sits on its atom, so within the model the
dipole of the occupied states is exactly :math:`\sum_i (Z_i - n_i)\,z_i` (the tight-binding
Berry phase is the trace of the projected position operator). Inside every crystalline layer
the cumulative charge per area :math:`Q(z)` is periodic; its period average jumps across a
boundary by the bound sheet charge

.. math::

    \sigma = -(\mathbf P_B - \mathbf P_A)\cdot\hat{\mathbf n}.

Terminations are counted automatically, and an interface *dipole* leaves the period average
unchanged, so it stays with the alignment steps and is not counted twice. A metal is treated
as an equipotential reservoir: the layers on either side of it are joined by one sheet carrying
the net charge enclosed between their interiors.

The sheets and the charge they move enter a bare (:math:`\varepsilon = 1`) Poisson equation
along the stacking normal (periodic, or field-free vacuum for a slab), and the model's own
electrons respond self-consistently: they screen the field, and when it would close the gap
they cross it — the electronic reconstruction of a polar surface, the 2D carrier gas at a polar
interface. The result is added to the on-site energies.

Checks on Tailwater V4 (see ``lineup_validation/polar/RESULTS.md``):

* ZnO(0001) slabs, 4–16 Zn–O double layers: the bound charge read from the slab is
  0.4827–0.4835 e per surface cell; the model's own bulk Berry phase gives 0.4834 (the
  surface theorem to 10\ :sup:`-4`) and the ionic Tasker/Noguera rule
  :math:`(1-2u)Z` gives 0.483. Self-consistently 0.47–0.48 e per cell crosses from the
  O face to the Zn face, and the interior field is screened out — the electronic
  reconstruction of the unreconstructed polar surface found by DFT.
* Bulk spontaneous polarization (zincblende reference, :func:`~tailwater.bulk_polarization`):
  AlN −0.099 / −0.082 C/m\ :sup:`2` against −0.090 (HSE) / −0.081 (LDA) at the same cells;
  ZnO −0.043 against −0.043 (GGA+mBJ). GaN comes out +0.058 against −0.035 (wrong sign: its
  total polarization is 7% high, and the effective value is a 3% residual of it).

Measured accuracy of the polar field (Tailwater V4)
-----------------------------------------------------

Against PBE on identical, fixed geometries, with the pseudopotentials the model was trained with:
Berry-phase polarization of the bulk layers for the bound charge, and the slope of the
macroscopic-averaged electrostatic potential inside each layer for the field
(``lineup_validation/polar/dftval``). Field ratios are Tailwater / DFT.

.. list-table::
   :header-rows: 1

   * - system
     - bound charge (C/m\ :sup:`2`): DFT / formal (default) / model charges
     - field ratio, formal (default)
     - field ratio, model charges
   * - GaN / AlN superlattice (6 + 6, a = 3.17 Å)
     - +0.028 / +0.048 / +0.138
     - 2.1 – 2.3
     - 5.9 – 6.5
   * - ZnO wurtzite / zincblende superlattice (6 + 6)
     - −0.014 / 0 / +0.013
     - 0 (no field applied)
     - −2.3 to −2.6 (wrong sign)
   * - ZnO(0001) slab, 6 double layers (compensated)
     - 0.48 e per cell in all three
     - 0.4
     - 0.4

The electrostatics is exact given its inputs — each field ratio is the bound-charge ratio times the
screening ratio. The bound charge defaults to **formal oxidation states** of each layer's composition on
the actual geometry (the ionic-limit polarization): it does not depend on the model's eigenvectors, and it
is closer to DFT than V4's own charges on every wurtzite tested, also for the spontaneous polarization
against the literature (GaN −0.022, AlN −0.081, ZnO −0.041 C/m\ :sup:`2` against −0.035, −0.090,
−0.043; V4's own charges give +0.058, −0.100, −0.043). It has no electronic (covalency, stacking)
contribution: polytypes of one compound get no sheet, and the GaN/AlN sheet is 1.7x DFT's. Screening is
the model's own: 20% weak for GaN/AlN, 2.5x weak for ZnO (a Penn-model estimate from the model's
eigenvalues was tried and is worse). **On V4 the polar field is semi-quantitative**: bound charges fixed
by formal charges (polar surfaces, heterovalent interfaces, nitride heterostructures) within ~2x in field,
small spontaneous-polarization differences not resolved.

Options that matter
-------------------

``labels``
    Separate layers of one chemistry (wurtzite / zincblende polytypes, strained and relaxed
    regions): the automatic domains follow chemistry only.
``polar_opts=dict(bound_charge="formal")`` (default) or ``"model"``
    Where the bound charge comes from: formal oxidation states of each layer's majority composition
    (passivating H, minority interface species, elemental layers and metals carry 0), or the model's
    own Loewdin charges (equal to its Berry-phase polarization by the surface theorem). One charge model
    serves the whole stack: when any layer has no charge-balanced formal assignment (a graded or
    off-stoichiometric layer), every layer uses the model's charges, flagged
    ``formal_charge_undefined``. Mixing the two would count the charge transferred at an interface on
    one side only and invent a bound sheet: on the Cao Si/SiO\ :sub:`2`/Al\ :sub:`2`\ O\ :sub:`3`/HfO\ :sub:`2`/Ru
    stack the Si film (with its interface O) against formal SiO\ :sub:`2` gave −3.8 e per cell.
``polar_sheets="significant"`` (default) or ``"all"``
    A sheet is applied when it exceeds both 2·10\ :sup:`-3` C/m\ :sup:`2` and three times the
    uncertainty of its two layers' averages. A crystalline layer (a plane period is found in its
    interior) is averaged over whole periods, exactly, so its uncertainty is ~0 and a real
    polarization jump passes. A layer without a period (amorphous, or too thin) has no
    well-defined macroscopic average: its uncertainty is the RMS of :math:`Q(z)` inside its window,
    the scale by which the average moves with where the charge is cut — so the random dipoles of
    amorphous layers (on the Cao Si/SiO\ :sub:`2`/Y\ :sub:`2`\ O\ :sub:`3`/HfO\ :sub:`2`/Ru stacks they reach
    ±2 e per cell) are reported, not applied (``"all"`` applies them).
``space_charge=False`` (default)
    A sheet next to a layer whose own bands cross the zero-field Fermi level (its interior has states
    at E_F, with its gap beside E_F) is charge the zero-field model already put across that layer's
    gap. It is reported, not applied; ``True`` applies it (band bending).
``lineup_opts``, ``polar_opts``
    Passed on to :class:`~tailwater.lineup.ZeroFieldLineup` and
    :func:`~tailwater.polar.planar_field` (``kT``, mixing, ``maxiter``, ``mode="sheets_only"`` to
    report without applying).

A self-consistent field that does not converge is **not applied**: the result keeps the zero-field
(aligned) model and carries the flag ``polar_not_converged`` with the reason. The iteration stops
early when the potential grows beyond three times the bare field of the applied sheets (at least
20 eV), which only a diverging iteration does, or when the residual has not fallen by 10% for 30
iterations.

Limits
------

* **Two inequivalent interfaces in one cell.** A periodic superlattice whose two interfaces differ
  (a heterovalent GaN/ZnO stack along *c*) has two different interface steps, and one flat-band
  alignment cannot satisfy both. The fitted offset is their compromise, the report flags
  ``loop_closure``, and ``summary()`` lists each interface's step: read the offset of the interface
  you care about there.
* **GPU memory.** Cells above about 10,000 orbitals can exhaust a 40 GB GPU in the alignment's
  eigenvector pass (the stage fails soft with ``alignment_failed``). Setting
  ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` before Python starts avoids the fragmentation
  (a 13,788-orbital AlN/InN cell then runs in 7 min on an A100).
* **Planar geometries only** for polarization. A wire or particle with polar ends needs a 3D
  Poisson solution (not yet implemented; flagged).
* **Screening is the model's own.** The self-consistent response uses the model's
  polarizability. For ZnO that is 2.5x too weak (clamped-ion
  :math:`\varepsilon_\infty` 1.4–1.5 against 3.7: V4's Zn s'/p' orbitals are not
  constrained element-wise), so ZnO fields come out ~2.5x too strong. The compensating charge
  and the metallisation do not depend on it.
* **The potential drop across a compensated polar slab is not a robust number.** It sits in the
  two surface layers, where the compensating charge spreads over two planes against a
  sheet-like bound charge, and it scales with the model's screening. The bound charge, the
  compensating charge, the metallisation and the screened interior are.
* The model is not exactly inversion-equivariant (a structure and its inversion image give
  polarizations that differ from exactly opposite by ~1% of a quantum). This enters the bound
  charges at the same level.
