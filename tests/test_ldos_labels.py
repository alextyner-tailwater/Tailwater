"""Orbital-resolved DOS must name species for NON-V4 responses too.

The API writes `active_projections` into meta.json only for the V4 family, so a
V2.0 bundle carries no slot metadata and `by="species"` used to put every
orbital into one group called "?" — silently, which reads as "the function is
broken". The `.win` returned with every response has the atoms and their
projections, so it is enough on its own.
"""
import numpy as np
import pytest

from tailwater.orbitals import active_projections_from_win
from tailwater.sparse import SparseHR

WIN = """num_wann = 36
begin_projections
Ga: s, p, d
As: s, p, d
end_projections

begin unit_cell_cart
Angstrom
 5.65  0.00  0.00
 0.00  5.65  0.00
 0.00  0.00  5.65
end unit_cell_cart

begin atoms_cart
Angstrom
Ga  0.00  0.00  0.00
As  1.41  1.41  1.41
end atoms_cart
"""


@pytest.fixture
def bundle(tmp_path):
    """A minimal stand-in for an API response directory: model + .win, no meta."""
    (tmp_path / "input.win").write_text(WIN)
    nw = 36                                   # 2 atoms x 18 slots (s,p,d spinor)
    cell = np.eye(3) * 5.65
    cart = np.repeat(np.array([[0.0, 0.0, 0.0], [1.41, 1.41, 1.41]]), 18, axis=0)
    rng = np.random.default_rng(0)
    n = 60
    shr = SparseHR(nw, rng.normal(size=nw),
                   rng.integers(0, nw, n), rng.integers(0, nw, n),
                   rng.integers(-1, 2, (n, 3)),
                   rng.normal(size=n) + 1j * rng.normal(size=n),
                   cell=cell, positions=cart)
    shr.save(str(tmp_path / "wannier90_hr.npz"))
    return tmp_path


def test_active_projections_from_win():
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        w = os.path.join(d, "input.win")
        open(w, "w").write(WIN)
        ap = active_projections_from_win(w, num_wann=36)
    assert [e["element"] for e in ap] == ["Ga", "As"]
    assert all(e["slots"] == list(range(18)) for e in ap)      # s+p+d spinor


def test_win_orbital_count_mismatch_is_refused():
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        w = os.path.join(d, "input.win")
        open(w, "w").write(WIN)
        with pytest.raises(ValueError, match="same request|SAME request"):
            active_projections_from_win(w, num_wann=99)


def test_species_are_resolved_from_the_sibling_win(bundle):
    """The headline case: npz next to its input.win, no meta.json."""
    from tailwater.ldos import orbital_groups
    g = orbital_groups(str(bundle / "wannier90_hr.npz"), by="species")
    assert set(g.members) == {"Ga", "As"}
    assert "?" not in g.members
    assert sum(len(v) for v in g.members.values()) == 36


def test_species_shell_groups(bundle):
    from tailwater.ldos import orbital_groups
    g = orbital_groups(str(bundle / "wannier90_hr.npz"), by="species-shell")
    assert set(g.members) == {"Ga s", "Ga p", "Ga d", "As s", "As p", "As d"}
    assert len(g.members["Ga d"]) == 10 and len(g.members["As p"]) == 6


def test_without_any_win_it_raises_instead_of_grouping_under_question_mark(bundle, tmp_path):
    """A '?' group is never a useful answer — say what is missing instead."""
    import shutil
    lonely = tmp_path / "lonely"
    lonely.mkdir()
    shutil.copy(bundle / "wannier90_hr.npz", lonely / "m.npz")
    from tailwater.ldos import orbital_groups
    with pytest.raises(ValueError, match="win="):
        orbital_groups(str(lonely / "m.npz"), by="species")
    # ...but the groupings that need no element symbols still work
    assert len(orbital_groups(str(lonely / "m.npz"), by="atom").members) == 2
    assert set(orbital_groups(str(lonely / "m.npz"), by="shell").members) == {"s", "p", "d"}


def test_explicit_win_argument_wins(bundle, tmp_path):
    import shutil
    lonely = tmp_path / "lonely2"
    lonely.mkdir()
    shutil.copy(bundle / "wannier90_hr.npz", lonely / "m.npz")
    from tailwater.ldos import orbital_groups
    g = orbital_groups(str(lonely / "m.npz"), by="species", win=str(bundle / "input.win"))
    assert set(g.members) == {"Ga", "As"}
