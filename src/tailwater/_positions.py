"""Orbital centres for tbmodels: wrap into the home cell and move the hoppings with them.

tbmodels stores ``pos`` in reduced coordinates inside [0, 1). Its constructor maps out-of-cell positions into the
cell and shifts the hoppings it was GIVEN, but hoppings added afterwards with ``Model.add_hop`` are taken at face
value. Building a model as ``Model(pos=...)`` followed by ``add_hop`` therefore wraps the centres while leaving
every R unchanged, which moves the position operator: band energies are untouched, but anything that reads the
centres (WannierBerri Berry curvature, AHC, SHC, optical / shift currents, ``hamilton(k, convention=1)``) goes
wrong. Atoms stored at a tiny negative coordinate (e.g. -2e-8 for an atom at the origin) trigger it.

Use :func:`wrap_reduced` before constructing the model and :func:`shift_R` on every hop:

    pos, nsh = wrap_reduced(tau)
    m = tbmodels.Model(pos=pos, ...)
    m.add_hop(t, i, j, shift_R(R, nsh, i, j))
"""
import numpy as np

_TOL = 1e-6


def wrap_reduced(tau):
    """Reduced orbital positions (n, 3) -> (positions in [0, 1) as a list, integer cell shifts n_i (n, 3)).

    The tolerance keeps coordinates within 1e-6 below a cell face in the home cell instead of flipping them to the
    far side."""
    tau = np.asarray(tau, float).reshape(-1, 3)
    nsh = np.floor(tau + _TOL).astype(int)
    pos = np.clip(tau - nsh, 0.0, 1.0 - 1e-12)
    return pos.tolist(), nsh


def shift_R(R, nsh, i, j):
    """Lattice vector of hop <i,0|H|j,R> after orbitals i and j were moved by -n_i and -n_j: R + n_j - n_i."""
    return tuple(int(x) for x in np.asarray(R, int) + nsh[j] - nsh[i])
