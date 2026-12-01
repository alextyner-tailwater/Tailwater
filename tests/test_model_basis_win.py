"""The DFT -> Wannier inputs follow the current model's basis (s'/p'), and the fine-tune reads them back."""
import pytest

pytest.importorskip("pymatgen")
from pymatgen.core import Lattice, Structure  # noqa: E402

import tailwater as tw  # noqa: E402
from tailwater import _dft_inputs as DI  # noqa: E402
from tailwater import dft  # noqa: E402


def _mo():
    return Structure(Lattice.cubic(3.147), ["Mo", "Mo"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def _cu():
    return Structure(Lattice.cubic(3.61), ["Cu"] * 4, [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])


def test_model_projections_rule():
    assert tw.model_projections(_mo()) == [["s", "p", "d", "s2"]] * 2
    assert tw.model_projections(_cu())[0] == ["s", "p", "d", "s2", "p2"]
    moo = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.2), ["Mo", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert all(p == (["s", "p", "d"] if s.specie.symbol == "Mo" else ["s", "p"])
               for p, s in zip(tw.model_projections(moo), moo))           # anion-coordinated: no s'
    nbal = Structure.from_spacegroup("Pm-3m", Lattice.cubic(3.0), ["Nb", "Al"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert tw.model_projections(nbal) == [["s", "p", "d", "s2"], ["s", "p"]]


def test_writer_lines_and_round_trip(tmp_path):
    (tmp_path / "s").mkdir()
    _mo().to(filename=str(tmp_path / "s" / "Mo.cif"))
    _cu().to(filename=str(tmp_path / "s" / "Cu.cif"))
    mats = {m["name"]: m for m in dft.write_wannier_inputs(tmp_path / "s", tmp_path / "out")}
    assert mats["Mo"]["num_wann"] == 40 and mats["Mo"]["basis"] == "Mo: s p d s′"
    assert mats["Cu"]["num_wann"] == 104 and mats["Cu"]["basis"] == "Cu: s p d s′ p′"
    win = tmp_path / "out" / "Mo" / "Mo.win"
    text = win.read_text()
    assert "f=0.00000000,0.00000000,0.00000000:l=0;l=1;l=2\nf=0.00000000,0.00000000,0.00000000:l=0:r=2" in text
    assert "f=0.00000000,0.00000000,0.00000000:l=0;l=1:r=2" in (tmp_path / "out" / "Cu" / "Cu.win").read_text()
    assert tw.parse_win_site_projections(str(win)) == [["s", "p", "d", "s2"]] * 2
    act = tw.active_orbitals_from_win(str(win))
    assert act[0] == ["s", "pz", "px", "py", "dz2", "dxz", "dyz", "dx2-y2", "dxy", "s2"]
    assert sum(2 * len(a) for a in act) == 40
    std = {m["name"]: m for m in dft.write_wannier_inputs(tmp_path / "s", tmp_path / "std", basis="standard")}
    assert std["Mo"]["num_wann"] == 36


def _win(tmp_path, proj, atoms="begin atoms_cart\nAngstrom\nMo 0 0 0\nMo 1.5735 1.5735 1.5735\nend atoms_cart"):
    p = tmp_path / "x.win"
    p.write_text("begin unit_cell_cart\nAngstrom\n3.147 0 0\n0 3.147 0\n0 0 3.147\nend unit_cell_cart\n"
                 f"{atoms}\nbegin_projections\n{proj}\nend_projections\n")
    return str(p)


def test_parser_spellings(tmp_path):
    assert tw.parse_win_site_projections(_win(tmp_path, "Mo: s, p, d, s'")) == [["s", "p", "d", "s2"]] * 2
    assert tw.parse_win_site_projections(_win(tmp_path, "Mo: l=0;l=1;l=2")) == [["s", "p", "d"]] * 2
    frac = "begin atoms_frac\nMo 0 0 0\nMo 0.5 0.5 0.5\nend atoms_frac"
    w = _win(tmp_path, "f=0,0,0:l=0;l=2\nf=0,0,0:l=0:r=2\nf=0.5,0.5,0.5:l=2", atoms=frac)
    assert tw.parse_win_site_projections(w) == [["s", "d", "s2"], ["d"]]
    assert tw.active_orbitals_from_win(_win(tmp_path, "Mo: l=1,mr=1"))[0] == ["pz"]
    with pytest.raises(ValueError, match="line by line"):     # element-wise s' line with 2 Mo atoms: not contiguous
        tw.parse_win_site_projections(_win(tmp_path, "Mo: s;p;d\nMo: l=0:r=2"))
    assert tw.parse_win_projections(_win(tmp_path, "Mo: s;p;d\nMo: l=0:r=2")) == {"Mo": ["s", "p", "d", "s2"]}
