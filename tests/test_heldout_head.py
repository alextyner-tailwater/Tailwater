"""tailwater.dft.test_head (the desktop app's held-out test) with a stand-in client: a perfect head scores 0."""
import copy
from pathlib import Path

import numpy as np
import pytest

import tailwater as tw
import tailwater.dft as D

DATA = Path(__file__).parent / "data"


def _shift(hr, de):
    h = copy.deepcopy(hr)
    h.on_site = h.on_site + de
    return h


@pytest.fixture
def al(tmp_path):
    pytest.importorskip("seekpath")
    pytest.importorskip("tbmodels")
    if not (DATA / "heldout_Al" / "wannier90_hr.dat").is_file():
        pytest.skip("test data not shipped with the sdist")
    root = tmp_path / "wan"
    (root / "Al").mkdir(parents=True)
    for f in ("wannier90.win", "wannier90_hr.dat"):
        (root / "Al" / f).write_bytes((DATA / "heldout_Al" / f).read_bytes())
    ref, win = D._reference_hr(root / "Al")
    from tailwater.multi_finetune import parse_win_fermi_energy
    head = tmp_path / "heads.pth"
    head.write_bytes(b"")
    return root, head, ref, win, parse_win_fermi_energy(win)


def test_wannier_mode(al, tmp_path):
    root, head, ref, win, ef = al

    class Client:
        def compute(self, st, head=None, **kw):
            return _shift(ref, -ef) if head else _shift(ref, -ef + 0.1)

    r = D.test_head(root, head, client=Client(), compare_raw=True, out_dir=tmp_path / "out", log=None)
    assert r.mean_mae < 1e-9 and r.mean_mae_raw >= 0.1 - 1e-6
    assert (tmp_path / "out" / "Al_bands.csv").is_file() and (tmp_path / "out" / "heldout.json").is_file()
    assert "Al" in r.summary()


def test_eigenvalue_mode(al, tmp_path, monkeypatch):
    root, head, ref, win, ef = al
    h0 = _shift(ref, -ef)
    kf = np.array([[i / 3, j / 3, k / 3] for i in range(3) for j in range(3) for k in range(3)])
    E = np.array([np.linalg.eigvalsh(h0.Hk(k).toarray()) for k in kf])
    st = tw.structure_from_win(win)
    (tmp_path / "eig" / "m").mkdir(parents=True)
    monkeypatch.setattr(D.DE, "find_output", lambda f: (str(f), "fake"))
    monkeypatch.setattr(D.DE, "read_folder", lambda f: dict(structure=st, kfrac=kf, eigs=E, reference="E_F", gap_eV=0.0,
                                                            code="vasp", spin="noncollinear", nk=len(kf)))

    class Client:
        def compute(self, st, head=None, **kw):
            return h0 if head else _shift(h0, 0.05)

    r = D.test_head(tmp_path / "eig", head, client=Client(), target="eigenvalues", log=None)
    assert r.mean_mae < 1e-9 and r.mean_mae_raw > 0


def test_missing_head(al):
    root, *_ = al
    with pytest.raises(FileNotFoundError):
        D.test_head(root, "/nonexistent/heads.pth", client=object(), log=None)
