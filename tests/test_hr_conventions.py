"""H(R) storage conventions: the half-storage rules that two modules got wrong.

Both bugs here were silent, both produced plausible-looking output, and both
were masked by the obvious spot-check:

* `SparseHR.hr_dict` assigned where it had to accumulate, so one shell of each
  +-R pair lost its partner's conjugate. fcc Cu happens to have no +-R shell
  collisions at all, so the natural small metal to test on stayed exact while a
  208-orbital cell was off by 3.9 eV.
* `surface_charge._hd_from_tbmodels` skipped R = 0 when hermitian-completing.
  tbmodels stores the on-site block HALVED, so every H(k) was short by half of
  it. `H_of_k`'s closing `0.5*(H + H^dag)` cannot catch that (the half-block is
  already hermitian) and `supercell_self_check` compares two Hamiltonians built
  from the same dict, so it reported ~1e-15.

Self-contained: synthetic models only, no data files.
"""
import numpy as np
import pytest

from tailwater.sparse import SparseHR  # noqa: E402


def _toy(nw=4, seed=0, both_shells=True):
    """A hermitian-completable model in SparseHR's half-storage form.

    Each physical element H_ij(R) may be labelled (i, j, R) or (j, i, -R); the
    invariant is that exactly ONE of the two is stored. With `both_shells`, some
    elements are stored under +R labels and DIFFERENT ones under -R labels, so
    both shells are populated while no element is stored twice. The element sets
    are disjoint by construction — a full (i, j) loop on +R would put every -R
    entry's partner on +R and break the invariant.

    This is the configuration real models are in: si has 8 such +-R shell pairs,
    mgse 6, cu222 16 — and fcc Cu has none, which is why it stayed exact.
    """
    rng = np.random.default_rng(seed)
    rows, cols, Rs, vals = [], [], [], []

    def add(i, j, R):
        rows.append(i % nw); cols.append(j % nw); Rs.append(R)
        vals.append(rng.normal() + 1j * rng.normal())

    # +R-labelled elements
    for n in (1, 2):
        for i, j in ((0, 1), (0, 2), (1, 2)):
            add(i, j, (n, 0, 0))
            add(i, j, (0, n, 0))
    add(0, 0, (0, 0, 1))            # a shell with no -R partner stored
    if both_shells:
        # -R-labelled elements whose partners (j, i, +R) are NOT in the sets above
        for i, j in ((2, 3), (1, 3), (3, 0)):
            add(i, j, (-1, 0, 0))
            add(i, j, (0, -2, 0))
    return SparseHR(num_wann=nw, on_site=rng.normal(size=nw),
                    rows=np.array(rows), cols=np.array(cols),
                    Rs=np.array(Rs, dtype=int), vals=np.array(vals, dtype=complex),
                    cell=np.eye(3) * 3.0, positions=np.zeros((nw, 3)))


K_POINTS = [[0, 0, 0], [0.25, 0.37, 0.13], [0.5, 0.5, 0.5], [-0.3, 0.11, 0.42]]


@pytest.mark.parametrize("both_shells", [True, False])
def test_hr_dict_is_hermitian_in_R(both_shells):
    """H(-R) == H(R)^dag for every stored shell."""
    hd = _toy(both_shells=both_shells).hr_dict()
    for R, M in hd.items():
        mR = tuple(-x for x in R)
        assert mR in hd, f"shell {R} has no -R partner"
        assert np.abs(np.asarray(hd[mR].todense())
                      - np.asarray(M.todense()).conj().T).max() < 1e-12


@pytest.mark.parametrize("both_shells", [True, False])
def test_hr_dict_sums_to_Hk(both_shells):
    """Summing hr_dict must reproduce Hk — it is the documented use."""
    shr = _toy(both_shells=both_shells)
    hd = shr.hr_dict()
    for k in K_POINTS:
        H = sum(np.asarray(M.todense()) * np.exp(2j * np.pi * np.dot(R, k))
                for R, M in hd.items())
        ref = shr.Hk(k).toarray()
        assert np.abs(H - ref).max() < 1e-11


def test_both_pm_shells_are_actually_populated():
    """Guard the guard: the `both_shells` fixture must really trigger the case.

    If this ever stops holding, the tests above silently stop covering the bug.
    """
    shr = _toy(both_shells=True)
    shells = {tuple(int(x) for x in r) for r in np.asarray(shr.Rs)}
    collisions = [R for R in shells if tuple(-x for x in R) in shells and R != (0, 0, 0)]
    assert collisions, "fixture no longer populates both shells of a +-R pair"
    # and the per-entry forward-only invariant must still hold
    entries = {(int(i), int(j), tuple(int(x) for x in R))
               for i, j, R in zip(shr.rows, shr.cols, np.asarray(shr.Rs))}
    dupes = [(i, j, R) for (i, j, R) in entries
             if (j, i, tuple(-x for x in R)) in entries]
    assert not dupes, "fixture violates the per-entry +-R invariant"


def test_surface_charge_matches_tbmodels():
    """surface_charge's H(k) must equal tbmodels' own hamilton()."""
    tbmodels = pytest.importorskip("tbmodels")
    import tailwater.surface_charge as sc
    shr = _toy(nw=3, seed=2)
    m = shr.to_tbmodels(uc=shr.cell)
    model = sc._hd_from_tbmodels(m)
    for k in K_POINTS:
        got = np.linalg.eigvalsh(np.asarray(sc.H_of_k(model, k)))
        ref = np.linalg.eigvalsh(np.asarray(m.hamilton(k=np.array(k, dtype=float))))
        assert np.abs(got - ref).max() < 1e-10


def test_surface_charge_onsite_block_is_not_halved():
    """The R=0 block must be the FULL on-site matrix.

    tbmodels stores it halved and restores it with the same h.c. sum it applies
    to every other R, so skipping R=0 in the completion leaves exactly half.
    """
    pytest.importorskip("tbmodels")
    import tailwater.surface_charge as sc
    shr = _toy(nw=3, seed=3)
    m = shr.to_tbmodels(uc=shr.cell)
    stored = m.hop[(0, 0, 0)]
    stored = np.asarray(stored.todense() if hasattr(stored, "todense") else stored)
    built = np.asarray(sc._hd_from_tbmodels(m)["Hd"][(0, 0, 0)])
    assert np.abs(built - (stored + stored.conj().T)).max() < 1e-12
    # and it is NOT the stored half
    assert np.abs(built - stored).max() > 1e-6
