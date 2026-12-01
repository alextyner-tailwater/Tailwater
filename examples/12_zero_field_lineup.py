"""Zero-field potential lineup: band alignment of a heterostructure from a Tailwater H(R).

A local (nearsighted) model aligns the two sides of an interface correctly within a few
angstrom, but further away every material drifts back to its own energy zero (the VBM of an
insulator, E_F of a metal). The lineup rebuilds the piecewise-constant macroscopic potential
of the zero-field (flat-band) limit from the model's own interface steps and returns an
aligned Hamiltonian.

    python 12_zero_field_lineup.py stack.extxyz wannier90_hr.npz [labels_array]

Produces
    lineup_out/lineup_hr.npz        aligned SparseHR (drop-in for bands / DOS / NEGF)
    lineup_out/lineup_report.json   domains, interface steps, flat-band edges, flags
    lineup_out/lineup_profile.png   band reference per cell, raw vs aligned
    lineup_out/lineup_map.png       LDOS band image (position vs energy), aligned
    lineup_raw_vs_aligned.png       the same band image before / after, side by side
"""
import sys

import matplotlib.pyplot as plt
from ase.io import read

from tailwater import SparseHR, ZeroFieldLineup

STRUCT = sys.argv[1] if len(sys.argv) > 1 else "stack.extxyz"
HR = sys.argv[2] if len(sys.argv) > 2 else "wannier90_hr.npz"
LABELS = sys.argv[3] if len(sys.argv) > 3 else None     # e.g. "reg": a per-atom array in the extxyz

atoms = read(STRUCT)
hr = SparseHR.load(HR)

# reference="metal": every metallic domain is fixed at its own zero (= its Fermi level).
# Without a metal, pass the label of the domain to hold fixed; energies are then relative to it.
res = ZeroFieldLineup(hr, atoms, reference="metal", labels=LABELS).run()

print(res.summary())            # domains, levels, interface steps, validity flags
print(res.flat_band())          # per insulating domain: vb, cb, gap; E_F - E_V with a metal
res.save("lineup_out")          # aligned H(R) + report + figures

# the band image before and after
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
res.plot_map(which="raw", ax=axs[0])
res.plot_map(which="aligned", ax=axs[1])
fig.tight_layout()
fig.savefig("lineup_raw_vs_aligned.png", dpi=150)

# the aligned model is an ordinary SparseHR
aligned = res.hr
aligned.save("aligned_hr.npz")
