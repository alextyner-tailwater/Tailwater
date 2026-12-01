"""Fine-tune targets whose atoms carry extra shells (s' only, as Mo; s' + p', as Cu): orbitals come from the graph flags."""
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tailwater.multi_finetune import (NUM_ELEMENTS, active_orbitals_from_graph,  # noqa: E402
                                      infer_active_orbitals_from_hr)


def _graph(slot_counts, norb=26):
    nf = torch.zeros(len(slot_counts), NUM_ELEMENTS + norb)
    for a, n in enumerate(slot_counts):
        nf[a, NUM_ELEMENTS:NUM_ELEMENTS + n] = 1.0          # API layout: s, p, d, then s', p' (spinor pairs)
    return types.SimpleNamespace(node_features=nf)


def _hr(block_sizes):
    pos = np.concatenate([np.full((n, 3), 0.1 * a) for a, n in enumerate(block_sizes)])
    return types.SimpleNamespace(pos=pos, size=len(pos))


def test_s_prime_only_atom_reads_from_flags():
    g = _graph([20, 20])                                     # Mo: s+p+d+s'
    orbs = active_orbitals_from_graph(g, _hr([20, 20]))
    assert orbs[0] == ["s", "pz", "px", "py", "dz2", "dxz", "dyz", "dx2-y2", "dxy", "s2"]
    with pytest.raises(ValueError):                          # the count table alone cannot name 20
        infer_active_orbitals_from_hr(_hr([20, 20]), norb=26)


def test_mixed_cell_and_full_26():
    g = _graph([26, 18, 8])                                  # Cu-like, Ga-like, Al-like
    orbs = active_orbitals_from_graph(g, _hr([26, 18, 8]))
    assert [2 * len(o) for o in orbs] == [26, 18, 8] and orbs[0][-4:] == ["s2", "pz2", "px2", "py2"]


def test_restricted_projection_falls_back():
    g = _graph([20, 20])
    assert active_orbitals_from_graph(g, _hr([10, 10])) is None   # e.g. a d-only DFT Wannierization
