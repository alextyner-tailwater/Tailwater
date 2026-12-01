Band alignment
==============

A Tailwater Hamiltonian is *local*: every matrix element comes from the atomic
environment within a few angstrom, and the energy zero it learned is a
per-structure convention (the valence-band maximum of an insulator, the Fermi
level of a metal). Inside a heterostructure the model therefore places every layer
close to its own zero, and the band offsets between layers come out compressed —
the long-range (macroscopic) electrostatic potential that carries an interface
dipole through a whole layer is not something a local model can represent.

``ZeroFieldLineup`` restores it. In the zero-field limit (undoped, charge-neutral
layers at flat band) the macroscopic potential is piecewise constant: flat inside
every layer, stepping only at interfaces. The lineup finds the layers (domains) and
interfaces, flattens each layer onto one level, and sets the level steps.

.. code-block:: python

    from tailwater import ZeroFieldLineup

    res = ZeroFieldLineup(hr, atoms, labels="reg", steps="neutrality").run()
    res.hr               # SparseHR with aligned on-site energies: bands, DOS, LDOS, NEGF
    res.vbm_offsets()    # valence-band offsets between neighbouring layers
    res.report()         # domains, steps (with their N / D / S parts), flags
    res.plot_map()       # LDOS band image of the aligned structure

Where the steps come from
-------------------------

``steps="frozen"`` (default) or ``"self_consistent"``
    The model's own local alignment of the two layers at each interface, measured
    once on the raw model or re-measured as the alignment proceeds. Offsets come out
    about half their DFT size (slope 0.47 on InterMat).

``steps="neutrality"``
    The screened charge-neutrality step of :mod:`tailwater.neutrality`:

    .. math::

        \mathrm{VB}_B - \mathrm{VB}_A = N + S\,D

    * :math:`N` — charge-neutrality (branch-point) alignment of the two layer
      interiors. The branch point is the Moench/Schleife average of the top two
      valence and the bottom conduction state per atom pair, read from the
      eigenstates projected onto each interior, so amorphous layers work.
    * :math:`D` — the model's own branch-point mismatch in the interface zone
      (within ``joint_depth`` of the interface), where it sees both materials on
      one energy zero.
    * :math:`S = 1/(1 + 0.1(\varepsilon_\infty - 1)^2)` — Moench's pinning factor,
      from clamped-ion dielectric constants computed in situ by a tight-binding
      Kubo sum on each layer (harmonic mean of the two layers). At a metal contact
      the Fermi level is pinned at the insulator's neutrality level and :math:`S`
      is the insulator's.

    Each metal (a group of touching metal domains) is first shifted so that the
    Fermi level of its own block of the Hamiltonian, filled with its valence
    electrons, is at 0 (``metal_fermi_zero=True``); the model's zero is the Fermi
    level only for the bulk metals it was trained on. A 2D layer or thin film whose
    only neighbour is a metal has no interior free of the metal's gap states, so
    its neutrality level depends on the alignment itself. It is re-read on the
    aligned model until the alignment stops moving (``neutrality_sc="auto"``, flag
    ``neutrality_self_consistent``). Every other layer keeps its single-pass readout.

    The band edges reported for each layer (``Domain.vbm``, ``Domain.cbm``, ``vbm_offsets()``) belong to
    the states of its interior, those with at least their even share of weight there. They are read on
    either side of the model's Fermi level when that gap contains the layer's branch point. Otherwise the
    Fermi level cuts through one of the layer's bands (a thin film whose band edge sits at E\ :sub:`F`), and
    the widest gap next to the branch point is taken. With ``steps="neutrality"`` the edges are a readout
    only: the aligned levels depend on each layer's branch point, dielectric constant and interface zone,
    and the edge readout cancels out of them.

    Zone and interior atoms are chosen in each layer's own stoichiometry: the
    branch-point windows count states per atom, so an O-rich slice of an oxide
    reads eV high and a cation-rich one eV low. Nothing external enters — no band
    offsets, gaps or dielectric constants.

``steps={(a, b): VB_b - VB_a, ...}``
    Imposed valence-band steps (for example from DFT on a small interface cell),
    propagated through a large structure. Interfaces not listed keep the model's
    step (and are flagged).

Accuracy
--------

Tailwater V4, no DFT input:

* **InterMat Table 2** (Choudhary et al., Digital Discovery 3, 1365 (2024); 21
  semiconductor valence-band offsets, explicit 48 Å superlattices): MAE
  0.34 eV against the r2SCAN interface calculations and 0.23 eV against
  experiment (non-polar pairs 0.24 / 0.18), with every sign right. The default
  steps give 0.44 / 0.45; InterMat's own DFT is 0.22–0.23 eV from experiment.
  The offsets are the reported band edges (``vbm_offsets()``). With the band-edge readout
  used before 2026-09-28, read at the model's Fermi level, the scores were 0.29 / 0.24 (non-polar
  0.27 / 0.22). The polar and heterovalent pairs moved by up to 0.7 eV: their zero-field interfaces
  are metallic and E\ :sub:`F` cuts their bands (GaN/ZnO −0.54 → −1.24 eV against −0.46 / −0.70).
  Through :func:`~tailwater.long_range` (``labels="region"``), which counts one interface per boundary plane of
  these planar cells, the scores are 0.31 / 0.23 eV (non-polar 0.24 / 0.18). The difference is GaN/ZnO: used on
  its own, the class (at least two bonds per contact patch) misses the cell's single-bond interface. With both
  interfaces the steps are −0.34 and +0.61 eV, the fitted offset is +0.00 eV, and ``loop_closure`` is flagged;
  read the step of the interface in question.
* **Dipole-layer Fermi-level swing** (Cao et al., ACS Appl. Electron. Mater. 7,
  721 (2025): Si/SiO₂/{Y₂O₃, a-Al₂O₃}/HfO₂/Ru):
  +0.41 to +0.69 eV (Al₂O₃ minus Y₂O₃) on stacks with 14–21 Å of SiO₂
  or clean, fully bonded interfaces. The paper's GGA supercells give +0.44 eV at the
  Si midgap (+0.66 at the conduction-band edge), and flat-band experiments about
  +0.5 V. The swing arises at the SiO₂/dipole-layer interface, where experiment
  locates it. With every Si and SiO₂ layer ≥ 14 Å and a graded Si|SiO₂
  interface, the SiO₂ valence band lands within 0.3 eV of the paper and the
  Si/SiO₂ offset is 2.1–2.2 eV (PBE literature 2.5). Across structural seeds
  the Si|SiO₂ and HfO₂|Ru terms agree to ±0.1 eV; the spread sits at the
  interfaces of the dipole layer itself, whose local bonding differs from seed to
  seed.

Limits
------

* **Layers need an interior.** A layer thinner than about twice ``joint_depth``
  (≈ 9 Å) has no region free of both interfaces; its neutrality level is then
  read on interface and MIGS states. On the paper's own 1-period SiO₂
  the swing ranges from −0.2 to +1.8 eV between structural seeds (+0.1 for the
  lowest-energy pair); only the seed average lands near the paper. Interface steps are local properties, so align a version of
  the stack in which every layer is at least ~10–14 Å thick and read the offsets
  there. Imposing those steps on the thin stack does not help, because the thin
  layer's own valence-band readout is then an interface state.
* **Absolute positions are less certain than differences.** On the Ru stacks the
  oxide valence bands land within 0.3–0.5 eV of the paper, but the Si substrate
  sits 0.3–0.7 eV too low, with its conduction band below the metal's Fermi
  level. When the aligned bands put the Fermi level inside a layer's band the
  report flags ``fermi_level_outside_gap``: in equilibrium that layer would take
  up charge (band bending), which a zero-field lineup does not model.
* **Thin semiconductor substrates: use** ``rigid_domains``. The default lineup
  flattens every cell of a layer onto one level. A few-plane Si film whose top
  plane is a sub-oxide (Si\ :sup:`2+`) differs from its interior by chemistry, not
  by model drift. Flattening it shifts the interface planes 0.6–1.1 eV against the
  interior and drags their conduction-edge states into the Si gap, tripling the
  interface in-gap DOS. ``rigid_domains=["<Si label>"]`` moves the film as one block
  and keeps the model's own interface; the aligned band positions and steps are
  unchanged.
* **Large systems:** above ``exact_max_orbitals`` (default 6000) the lineup's DOS
  switches from exact diagonalisation to a CPU kernel-polynomial expansion, which is
  very slow for the neutrality pass. On a GPU pass ``exact_max_orbitals=16000``.
* **Structural defects enter.** Gap states of under-coordinated atoms (3-fold Al
  in a melt-quenched a-Al₂O₃, dangling Si bonds) sit in the neutrality windows
  and in the valence-band readout.
* **The model's conduction bands matter.** The neutrality level averages
  conduction states, so V4's small Si gap and its II–VI conduction bands show
  up as the largest InterMat misses (Si/SiC, ZnSe/InP, ZnTe/AlSb).
