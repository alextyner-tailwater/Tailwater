"""The gap that straddles the energy reference, when the reference is a band edge.

Served models are VBM-referenced for gapped systems ("VBM = 0 for gapped
systems, E_F = 0 for metals"), so the reference sits exactly ON the valence-band
maximum. Two band boundaries then pass the straddle test — the gap below the
reference and the gap above it — and picking the first reported the gap BELOW,
i.e. an n_occ short by one multiplet and a gap that is not the band gap.
"""
import numpy as np

from tailwater.fermi import _gap_straddling_reference


def _spectrum(levels, nk=4):
    """[nk, nb] with every k identical — flat bands make the edges exact."""
    return np.tile(np.asarray(levels, float), (nk, 1))


def test_reference_on_the_vbm_takes_the_gap_above():
    # true occupancy 6, band gap 1.0 (0 -> 1); the decoy gap below is -3 -> 0.
    eigs = _spectrum([-5, -5, -3, -3, 0, 0, 1, 1])
    n_occ, vbm, cbm, gap = _gap_straddling_reference(eigs, reference=0.0, gap_tol=1e-3)
    assert n_occ == 6
    assert np.isclose(vbm, 0.0) and np.isclose(cbm, 1.0)
    assert np.isclose(gap, 1.0)


def test_midgap_reference_is_unambiguous():
    eigs = _spectrum([-5, -5, -3, -3, 0, 0, 1, 1])
    n_occ, vbm, cbm, gap = _gap_straddling_reference(eigs, reference=0.5, gap_tol=1e-3)
    assert n_occ == 6 and np.isclose(gap, 1.0)


def test_metal_returns_none():
    """A real metal needs DISPERSION: the lower band has to rise above the upper
    band's minimum. (Flat levels are never a metal — every consecutive pair is a
    gap, which is why a flat spectrum cannot test this.)"""
    eigs = np.array([[-0.5, 0.2],           # k0
                     [0.3, 1.0]])           # k1 -> VBM 0.3 > CBM 0.2, bands overlap
    assert _gap_straddling_reference(eigs, reference=0.0, gap_tol=1e-3) is None


def test_gap_tol_rejects_a_hairline_gap():
    """Reference inside a gap too small to count, with no wider gap straddling it."""
    eigs = _spectrum([-1.0, 0.0, 1e-5, 2.0])
    assert _gap_straddling_reference(eigs, reference=5e-6, gap_tol=1e-3) is None


def test_dispersive_bands_use_the_band_extrema():
    """VBM is the max over k of the lower band, CBM the min over k of the upper."""
    eigs = np.array([[-1.0, 1.0], [-0.5, 1.5], [-0.8, 1.2]])     # VBM -0.5, CBM 1.0
    n_occ, vbm, cbm, gap = _gap_straddling_reference(eigs, reference=-0.5, gap_tol=1e-3)
    assert n_occ == 1 and np.isclose(vbm, -0.5) and np.isclose(cbm, 1.0)
    assert np.isclose(gap, 1.5)


# --- family detection must not guess (see finetune_heads.data_family_of) -----

def test_data_family_of_refuses_a_non_graph():
    """A wrong-family head is wrong by tens of eV and says nothing, so a
    non-graph argument must raise rather than fall through to 'legacy'."""
    import pytest
    from tailwater.finetune_heads import data_family_of, default_heads_checkpoint_for
    for bad in ("V4", None, {"gdata": 1}, 3):
        with pytest.raises(TypeError):
            data_family_of(bad)
        with pytest.raises(TypeError):
            default_heads_checkpoint_for(bad)


def test_data_family_of_reads_the_width():
    import types
    import numpy as np
    from tailwater.finetune_heads import data_family_of, NUM_ELEMENTS
    v4 = types.SimpleNamespace(node_features=np.zeros((2, NUM_ELEMENTS + 26)), R_table=object())
    inv = types.SimpleNamespace(node_features=np.zeros((2, NUM_ELEMENTS + 18)), R_table=object())
    legacy = types.SimpleNamespace(node_features=np.zeros((2, NUM_ELEMENTS + 18)))
    assert data_family_of(v4) == "V4"          # width wins over R_table
    assert data_family_of(inv) == "INV"
    assert data_family_of(legacy) == "legacy"
