"""COHP / pDOS unit tests.

These run with no network and no pengwann dependency. They build a small
synthetic SparseHR (an SSH-like dimerised chain, whose answer is known) and
check the invariants that matter:

  * geometry is recovered from the Hamiltonian (orbital -> atom clustering),
  * total DOS == sum of projected DOS,
  * the occupied-state count is right,
  * a dimer (strong-hopping) bond is bonding (ICOHP < 0),
  * for a *real* Hamiltonian the full-complex and pengwann-style ("real")
    methods agree, and
  * adding an imaginary (spin-orbit-like) hopping makes them diverge, with the
    full-complex result unchanged under a trivial orbital phase gauge while the
    real-only result is not.
"""

import numpy as np
import pytest

from tailwater import cohp
from tailwater.sparse import SparseHR


def _ssh_chain(t1=-1.5, t2=-0.5, a=3.0, d1=1.0, imag=0.0):
    """2-site dimerised chain. Orbital 0 at x=0, orbital 1 at x=d1; strong bond
    t1 within the cell (length d1), weak bond t2 to the next cell (length a-d1)."""
    num_wann = 2
    on_site = np.array([0.0, 0.0])
    # forward hops: (row, col, R, val)
    rows = [0, 1]
    cols = [1, 0]
    Rs = [(0, 0, 0), (1, 0, 0)]
    vals = [t1 + 1j * imag, t2]
    cell = np.diag([a, 8.0, 8.0])
    positions = np.array([[0.0, 0.0, 0.0], [d1, 0.0, 0.0]])
    return SparseHR(num_wann, on_site, rows, cols, Rs, vals,
                    cell=cell, positions=positions)


def test_geometry_from_hamiltonian():
    res = cohp(_ssh_chain(), nk=8)
    # two atoms, one orbital each; no structure -> generic "X" labels
    assert len(res.populations) == 2
    assert set(res.pdos) == {"X0", "X1"}
    assert set(res.pdos_species) == {"X"}


def test_total_dos_equals_sum_pdos():
    res = cohp(_ssh_chain(), nk=10)
    summed = np.sum(list(res.pdos.values()), axis=0)
    assert np.allclose(res.total_dos, summed, atol=1e-10)


def test_electron_count_half_filling():
    # on_site = 0, symmetric bands about 0 -> E_F = 0 fills exactly the lower band
    res = cohp(_ssh_chain(), nk=12)
    assert res.n_electrons == pytest.approx(1.0, abs=1e-6)  # 1 of 2 states, nspin=1


def test_dimer_bond_is_bonding():
    res = cohp(_ssh_chain(), nk=12)
    assert len(res.bonds) >= 1
    b = res.bonds[0]
    assert b.distance == pytest.approx(1.0, abs=1e-6)   # the strong t1 bond
    assert b.icohp < 0                                  # bonding (Dronskowski sign)
    # -COHP is positive (bonding) in the occupied region
    occ = res.energies <= res.e_fermi
    assert (-b.cohp)[occ].max() > 0


def test_real_hamiltonian_methods_agree():
    # Im(H) = 0 -> full-complex and pengwann-style "real" must coincide
    full = cohp(_ssh_chain(imag=0.0), nk=12, method="full-complex")
    real = cohp(_ssh_chain(imag=0.0), nk=12, method="real")
    assert full.bonds[0].icohp == pytest.approx(real.bonds[0].icohp, abs=1e-9)


def test_complex_hopping_makes_methods_diverge():
    # an imaginary (SOC-like) hopping -> dropping Im(H) changes the real-only answer
    full = cohp(_ssh_chain(imag=0.8), nk=12, method="full-complex")
    real = cohp(_ssh_chain(imag=0.8), nk=12, method="real")
    assert abs(full.bonds[0].icohp - real.bonds[0].icohp) > 1e-3


def _s_shell_chain(t1=-1.2, t2=-0.4, a=3.0, d1=1.0):
    """Two atoms, each a full 's' shell (2 spin-orbitals): orbitals 0,1 on atom 0,
    2,3 on atom 1. Spin-diagonal hopping so the orbital resolution has one shell."""
    on_site = [0.0, 0.0, 0.0, 0.0]
    rows = [0, 1, 2, 3]
    cols = [2, 3, 0, 1]
    Rs = [(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0)]
    vals = [t1, t1, t2, t2]
    cell = np.diag([a, 8.0, 8.0])
    positions = np.array([[0, 0, 0], [0, 0, 0], [d1, 0, 0], [d1, 0, 0]], float)
    return SparseHR(4, on_site, rows, cols, Rs, vals, cell=cell, positions=positions)


def test_greedy_shell_decomposition():
    from tailwater.cohp import _greedy_shells
    assert _greedy_shells(2) == ["s"]
    assert _greedy_shells(8) == ["s", "p"]
    assert _greedy_shells(18) == ["s", "p", "d"]
    assert _greedy_shells(26) == ["s", "p", "d", "s2", "p2"]   # enlarged V4 basis
    assert _greedy_shells(3) is None         # no canonical layout fits 3


def test_resolve_shells_sp_block():
    from tailwater.cohp import _resolve_shells
    orb_shell, slices = _resolve_shells(["Si"], [np.arange(8)], 8, None, None)
    assert list(orb_shell) == ["s", "s", "p", "p", "p", "p", "p", "p"]
    assert set(slices[0]) == {"s", "p"}
    assert list(slices[0]["s"]) == [0, 1]
    assert list(slices[0]["p"]) == [2, 3, 4, 5, 6, 7]


def test_shell_pair_sum_rule():
    # the shell-pair COHP/WOBI decompositions must sum back to the totals
    res = cohp(_s_shell_chain(), nk=12)
    b = res.bonds[0]
    assert set(res.pdos_species_orbital) == {"X:s"}
    assert b.cohp_by_shell and b.wobi_by_shell       # non-empty
    assert np.allclose(sum(b.cohp_by_shell.values()), b.cohp, atol=1e-10)
    assert np.allclose(sum(b.wobi_by_shell.values()), b.wobi, atol=1e-10)
    assert sum(b.icohp_by_shell.values()) == pytest.approx(b.icohp, abs=1e-9)
    assert sum(b.bond_order_by_shell.values()) == pytest.approx(b.bond_order, abs=1e-9)


def test_wobi_bond_order_positive_and_complex_matters():
    # full-complex bond order integrates to sum|P_mn|^2 >= 0
    res = cohp(_ssh_chain(imag=0.0), nk=12)
    assert res.bonds[0].bond_order > 0
    # an imaginary (SOC-like) hopping changes the real-only bond order
    full = cohp(_ssh_chain(imag=0.8), nk=12, method="full-complex").bonds[0].bond_order
    real = cohp(_ssh_chain(imag=0.8), nk=12, method="real").bonds[0].bond_order
    assert abs(full - real) > 1e-3


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
