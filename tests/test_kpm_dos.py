"""Regression tests for the KPM core (`_kpm_1d`) and its DOS reconstruction.

This file exists because the Chebyshev recursion was once wrong in four
independent ways at the same time, and every symptom was plausible-looking: the
DOS came back negative across the interior, with spurious spikes at the spectral
edges, integrating to the wrong sign. Each test below pins one property that was
violated then, so a re-break is loud.

Everything is self-contained — a seeded random Hermitian matrix, no data files.
"""
import numpy as np
import pytest

scipy_sparse = pytest.importorskip("scipy.sparse")

from tailwater._compat import trapezoid  # noqa: E402
from tailwater.wannier_wizard import _dos_reconstruct, _kpm_1d, broaden  # noqa: E402


def _hermitian(dim, seed=7):
    """A random Hermitian matrix, its eigenvalues, and a safe KPM half-width."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    h = (a + a.conj().T) / (2 * np.sqrt(dim))
    ev = np.linalg.eigvalsh(h)
    return h, ev, 1.05 * np.abs(ev).max()


def _phase_probes(dim, n_probes, rows=None, seed=11):
    """Unit-MODULUS random phases, optionally supported only on `rows`.

    The magnitude matters: drawing the phase from a COMPLEX uniform makes
    |psi| random, and the estimator then converges to 0.0796x the trace.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(dim) if rows is None else np.asarray(rows)
    psi = np.zeros((dim, n_probes), dtype=np.complex128)
    psi[idx] = np.exp(2j * np.pi * rng.random((idx.size, n_probes)))
    return psi


def _exact_traces(h_scaled, n_moments):
    """Tr T_n(H) by explicit Chebyshev recursion on the dense matrix."""
    prev = np.eye(h_scaled.shape[0], dtype=complex)
    curr = h_scaled.astype(complex)
    out = [float(np.trace(prev).real), float(np.trace(curr).real)]
    for _ in range(2, n_moments):
        prev, curr = curr, 2 * h_scaled @ curr - prev
        out.append(float(np.trace(curr).real))
    return np.asarray(out)


def test_moments_match_exact_chebyshev_traces():
    """The moments must estimate Tr T_n(H~), to within the stochastic floor."""
    dim, n_moments, n_probes = 200, 256, 4096
    h, _, half = _hermitian(dim)
    mu = _kpm_1d(scipy_sparse.csr_matrix(h / half), NC=n_moments, NR=n_probes,
                 psi_in=_phase_probes(dim, n_probes), avg_output=True)
    exact = _exact_traces(h / half, n_moments)

    # sqrt(dim/n_probes) is the size of the random-phase estimator's error.
    floor = np.sqrt(dim / n_probes)
    assert np.abs(mu - exact).max() < 8 * floor
    assert np.abs(mu - exact).mean() < floor


def test_mu0_is_the_probe_norm_not_one():
    """mu_0 = <psi|psi>, never a hard-coded 1.

    Hard-coding 1 while every other moment sits on the trace scale is the bug
    that made the DOS negative: the even doubling relation subtracts mu_0, so
    each even moment was off by exactly (<psi|psi> - 1) -- on this matrix,
    mu_4 came back as +198.66 against an exact -0.36.
    """
    dim, n_moments, n_probes = 200, 256, 4096
    h, _, half = _hermitian(dim)
    mu = _kpm_1d(scipy_sparse.csr_matrix(h / half), NC=n_moments, NR=n_probes,
                 psi_in=_phase_probes(dim, n_probes), avg_output=True)
    exact = _exact_traces(h / half, n_moments)

    assert mu[0] == pytest.approx(dim, rel=1e-6)
    assert abs(mu[4] - exact[4]) < 1.0


def test_odd_moments_are_not_index_shifted():
    """The odd relation needs alpha_{n+1}, the vector just produced.

    Pairing it with alpha_{n-1} instead shifts every odd moment by two slots,
    whose signature is mu_3 coming out as a verbatim copy of mu_1.
    """
    dim, n_moments, n_probes = 200, 256, 4096
    h, _, half = _hermitian(dim)
    mu = _kpm_1d(scipy_sparse.csr_matrix(h / half), NC=n_moments, NR=n_probes,
                 psi_in=_phase_probes(dim, n_probes), avg_output=True)
    exact = _exact_traces(h / half, n_moments)

    assert abs(mu[3] - mu[1]) > 1e-6, "mu_3 == mu_1: odd moments are shifted"
    assert abs(mu[3] - exact[3]) < 1.0


def test_every_moment_slot_is_filled():
    """A loop bound of NC//2 leaves the last two moments at zero."""
    dim, n_moments, n_probes = 64, 128, 512
    h, _, half = _hermitian(dim)
    mu = _kpm_1d(scipy_sparse.csr_matrix(h / half), NC=n_moments, NR=n_probes,
                 psi_in=_phase_probes(dim, n_probes), avg_output=True)
    assert np.count_nonzero(mu) == n_moments


@pytest.mark.parametrize("dim,n_moments,view", [(128, 512, 0.15), (256, 1024, 0.10)])
def test_kpm_dos_matches_diagonalization(dim, n_moments, view):
    """KPM DOS vs direct diagonalisation + Gaussian smearing.

    Both are viewed at the same resolution, which has to be coarser than the
    mean level spacing: at KPM's own resolution the comparison would be testing
    where individual levels sit, not the density.
    """
    n_probes = 256
    h, ev, half = _hermitian(dim)
    mu = _kpm_1d(scipy_sparse.csr_matrix(h / half), NC=n_moments, NR=n_probes,
                 psi_in=_phase_probes(dim, n_probes), avg_output=True)
    energies, dos = _dos_reconstruct(mu, half, E_range=(ev.min() - 0.3, ev.max() + 0.3),
                                     N_tilde=2000, NC=n_moments)
    dos = np.nan_to_num(dos)
    assert view > (ev.max() - ev.min()) / dim, "view must exceed the level spacing"

    step = energies[1] - energies[0]
    kpm_view = broaden(energies, energies, view, weights=dos * step)
    ref_view = broaden(ev, energies, view)
    assert np.abs(kpm_view - ref_view).max() < 0.05 * ref_view.max()

    # states/eV: the DOS integrates to the number of states, and is a density
    assert trapezoid(dos, energies) == pytest.approx(dim, rel=2e-3)
    assert dos.min() > -1e-3 * dos.max()


def test_dos_is_nonnegative_with_default_random_probes():
    """The unseeded path too -- these two properties are statistically robust."""
    dim, n_moments = 128, 512
    h, ev, half = _hermitian(dim, seed=3)
    mu = _kpm_1d(scipy_sparse.csr_matrix(h / half), NC=n_moments, NR=256, avg_output=True)
    energies, dos = _dos_reconstruct(mu, half, E_range=(ev.min() - 0.3, ev.max() + 0.3),
                                     N_tilde=2000, NC=n_moments)
    dos = np.nan_to_num(dos)
    assert dos.min() > -1e-3 * dos.max()
    assert trapezoid(dos, energies) == pytest.approx(dim, rel=5e-3)


@pytest.mark.parametrize("n_rows", [1, 16, 64])
def test_projected_probes_integrate_to_the_group_size(n_rows):
    """The normalization contract, and the reason `_kpm_1d` does NOT divide by N.

    Probes supported on a subset of orbitals estimate Tr[P delta(E-H)], so the
    DOS integrates to the size of that subset. Three of the four callers rely on
    this -- SurfaceSpectralDensity (a surface layer), local_dos (an orbital
    group) and orbital_weights (a single orbital, where a 1/N factor would be
    off by N). Dividing by N inside the recursion would break all three.
    """
    dim, n_moments, n_probes = 128, 512, 64
    h, ev, half = _hermitian(dim, seed=5)
    psi = _phase_probes(dim, n_probes, rows=np.arange(n_rows))
    mu = _kpm_1d(scipy_sparse.csr_matrix(h / half), NC=n_moments, NR=n_probes,
                 psi_in=psi, avg_output=True)
    # rel=1e-6, not tighter: the CPU recursion runs in complex64 on purpose
    # (KPM's stochastic error dwarfs float32 noise). A real normalization bug
    # would be off by a factor of N, not by 5e-9.
    assert mu[0] == pytest.approx(n_rows, rel=1e-6)

    energies, dos = _dos_reconstruct(mu, half, E_range=(ev.min() - 0.3, ev.max() + 0.3),
                                     N_tilde=2000, NC=n_moments)
    assert trapezoid(np.nan_to_num(dos), energies) == pytest.approx(n_rows, rel=5e-3)
