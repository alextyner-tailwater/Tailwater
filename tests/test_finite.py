"""tailwater.finite: exact supercells, open boundaries, region cuts, vacancies, on-site shifts, disorder."""
import numpy as np
import pytest
from ase import Atoms

from tailwater import finite as F
from tailwater.conventions import kmesh
from tailwater.hr import eig

from tb_toys import cubic_s, ssh_chain


def po_atoms(a=3.0):
    return Atoms("Po", cell=np.eye(3) * a, positions=[[0, 0, 0]], pbc=True)


def test_coset_reps_count():
    M = np.array([[2, 1, 0], [0, 2, 0], [0, 0, 1]])
    assert len(F.coset_reps(M)) == 4


def test_supercell_folds_bands_exactly():
    hr, at = cubic_s(), po_atoms()
    M = np.diag([2, 2, 1])
    at2, hr2, info = F.build(at, M, hr=hr)
    assert len(at2) == 4 and hr2.num_wann == 4
    # supercell eigenvalues at K = primitive eigenvalues at the folded k-points
    E2 = np.sort(eig(hr2, [[0.5, 0.0, 0.25]])[0])
    ks = [[(0.5 + i) / 2, (0.0 + j) / 2, 0.25] for i in range(2) for j in range(2)]
    E1 = np.sort(eig(hr, ks).ravel())
    assert np.allclose(E1, E2)


def test_open_boundaries_drop_crossing_hops():
    hr, at = cubic_s(), po_atoms()
    at2, hr2, _ = F.build(at, np.diag([4, 1, 1]), open_axes=[0], vacuum=10.0, hr=hr)
    assert np.all(hr2.Rs[:, 0] == 0)
    assert at2.cell[0, 0] > 4 * 3.0


def test_remove_shift_anderson_substitute_add():
    hr, at = cubic_s(), po_atoms()
    at2, hr2, _ = F.build(at, np.diag([3, 1, 1]), hr=hr)
    at3, hr3 = F.remove_atoms(at2, hr2, [1])
    assert len(at3) == 2 and hr3.num_wann == 2
    h4 = F.shift_onsite(hr2, at2, {0: 0.5})
    assert np.isclose(h4.on_site[0] - hr2.on_site[0], 0.5)
    h5, v = F.anderson(hr2, at2, W=1.0, seed=3)
    assert np.all(np.abs(v) <= 0.5) and not np.allclose(h5.on_site, hr2.on_site)
    s = F.substitute(at2, {0: "Bi"})
    assert s.get_chemical_symbols()[0] == "Bi"
    s2 = F.add_atoms(at2, [("H", [0.5, 0.5, 0.5])])
    assert len(s2) == 4
    assert F.min_distance_to(s2, 3) > 0


def test_rehome_isospectral():
    hr = ssh_chain()
    hr.positions = hr.positions.copy()
    hr.positions[1, 0] += hr.cell[0, 0]
    at = Atoms("H2", cell=hr.cell, positions=hr.positions - [hr.cell[0, 0], 0, 0] * np.array([[0], [1]]), pbc=True)
    h2, atom_of = F.rehome(hr, at)
    assert list(atom_of) == [0, 1]
    ks = kmesh([6, 1, 1])
    assert np.allclose(eig(h2, ks), eig(hr, ks))


def test_region_cut():
    hr, at = cubic_s(), po_atoms()
    at2, hr2, _ = F.build(at, np.diag([4, 4, 1]), hr=hr)
    at3, hr3, nrem = F.cut_region(at2, hr2, dict(shape="sphere", center=[0, 0, 0], radius=3.5))
    assert nrem > 0 and hr3.num_wann == len(at3)
