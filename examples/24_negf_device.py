"""Ballistic NEGF through a gated two-terminal device built from the bulk Hamiltonian (Quantum transport tab)."""
import numpy as np

import tailwater as tw
from tailwater.negf import Device

hr = tw.Client().compute(tw.structure.read("Cu.cif"))
dev = Device(hr, miller=(0, 0, 1), structure="Cu.cif", n_device=20, width=(1, 1), periodic=(True, True), nk=8)
dev.set_gate(0.5, 0.35, 0.65).set_bias(0.1).set_disorder(0.2, seed=1)
print(dev)
r = dev.transmission(np.linspace(-1, 1, 201))                # T(E) per transverse cell, reciprocity check
print(r["conductance_S"], r["current_A"], r["reciprocity"])
dev.current_map(0.0, "cu_current.png")                       # kwant streamlines
