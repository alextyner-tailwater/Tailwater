"""Regression tests for the Lopez-Sancho decimation.

Two things went wrong here historically, and the second was hidden by the first:

1. The bulk term accumulated ``HB + HL + HR`` instead of the two increments, so
   a whole extra copy of the on-site block entered every iteration and ``HB``
   grew without bound. The recursion still *looked* converged, because the
   inflated ``HB`` over-suppressed g = (z - HB)^-1 and killed the increments.
2. Once that was fixed the recursion genuinely converged -- and the old ``NN=5``
   default turned out to be nowhere near enough, because it had been calibrated
   against the over-damped version.

The reference is the Lopez-Sancho implementation in
``ru_interconnect/scripts/negf_qttools.py::surface_gf_ls``, transcribed here in
plain numpy so the test is self-contained.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tailwater.wannier_wizard import (_recursion_torch,  # noqa: E402
                                      _recursion_torch_batched)


def reference_surface_gf(h00, h01, energy, eta, max_iter=400, tol=1e-12):
    """Plain-numpy transcription of negf_qttools.surface_gf_ls.

    Returns (surface Green's function, bulk self-energy eps, iterations used).
    """
    dim = h00.shape[0]
    w = (energy + 1j * eta) * np.eye(dim, dtype=complex)
    alpha, beta = h01.copy(), h01.conj().T.copy()
    eps_s, eps = h00.copy(), h00.copy()
    used = max_iter
    for it in range(max_iter):
        g = np.linalg.inv(w - eps)
        agb, bga = alpha @ g @ beta, beta @ g @ alpha
        eps_s = eps_s + agb
        eps = eps + agb + bga
        alpha, beta = alpha @ g @ alpha, beta @ g @ beta
        if np.abs(alpha).max() < tol and np.abs(beta).max() < tol:
            used = it + 1
            break
    return np.linalg.inv(w - eps_s), eps, used


def _blocks(dim, seed, coupling=1.0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    h00 = (a + a.conj().T) / 2
    h01 = coupling * (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    return h00, h01


def _as_batch(x):
    return torch.as_tensor(x, dtype=torch.complex128).unsqueeze(0)


def _surface_density(h00, h01, energy, eta, NN):
    al, _ = _recursion_torch_batched(_as_batch(h00), _as_batch(h01),
                                     torch.tensor([energy], dtype=torch.float64),
                                     NN=NN, eps=eta)
    return float(al[0])


@pytest.mark.parametrize("dim,seed,coupling", [(4, 1, 1.0), (4, 2, 1.0),
                                               (8, 3, 1.0), (4, 9, 0.2), (4, 9, 2.0)])
def test_batched_matches_reference(dim, seed, coupling):
    """The batched recursion must reproduce the validated reference."""
    h00, h01 = _blocks(dim, seed, coupling)
    energy, eta = 0.1, 0.005
    g_ref, _, _ = reference_surface_gf(h00, h01, energy, eta)
    a_ref = -np.trace(g_ref).imag / np.pi
    assert _surface_density(h00, h01, energy, eta, NN=30) == pytest.approx(a_ref, rel=1e-6)


def test_bulk_self_energy_converges():
    """||HB|| must settle, and onto the reference's bulk self-energy.

    The old bug's signature was ||HB|| growing linearly with NN (15.6, 36.5,
    57.3, 88.6 at NN = 1, 3, 5, 8) while the reference stayed put.
    """
    h00, h01 = _blocks(4, 1)
    _, eps_ref, _ = reference_surface_gf(h00, h01, 0.1, 0.005)
    norms = []
    for nn in (5, 10, 20, 40):
        *_, hb = _recursion_torch(torch.as_tensor(h00, dtype=torch.complex128),
                                  torch.as_tensor(h01, dtype=torch.complex128),
                                  0.1, NN=nn, eps=0.005)
        norms.append(float(torch.linalg.matrix_norm(hb)))
    assert norms[-1] == pytest.approx(np.linalg.norm(eps_ref), rel=1e-6)
    assert norms[-1] == pytest.approx(norms[-2], rel=1e-9), "HB still drifting with NN"


@pytest.mark.parametrize("dim,seed", [(4, 1), (4, 2), (8, 3)])
def test_result_is_stable_from_NN_20_to_40(dim, seed):
    """Past convergence, more iterations must change nothing."""
    h00, h01 = _blocks(dim, seed)
    energy, eta = 0.1, 0.005
    base = _surface_density(h00, h01, energy, eta, NN=20)
    for nn in (25, 30, 40):
        assert _surface_density(h00, h01, energy, eta, NN=nn) == pytest.approx(base, rel=1e-9)


def test_early_termination_is_not_silently_wrong():
    """NN=5 must differ from the converged answer -- the guard on the default.

    If this ever starts passing at NN=5, the recursion has been over-damped
    again and the surface Green's function is a finite-lead approximation.
    """
    h00, h01 = _blocks(4, 1)
    converged = _surface_density(h00, h01, 0.1, 0.005, NN=30)
    assert abs(_surface_density(h00, h01, 0.1, 0.005, NN=5) - converged) > 0.1 * abs(converged)


def test_scalar_and_batched_agree():
    """`_recursion_torch_batched`'s docstring promises mathematical identity."""
    h00, h01 = _blocks(4, 4)
    energy, eta = 0.25, 0.01
    al_s, ar_s, *_ = _recursion_torch(torch.as_tensor(h00, dtype=torch.complex128),
                                      torch.as_tensor(h01, dtype=torch.complex128),
                                      energy, NN=30, eps=eta)
    al_b, ar_b = _recursion_torch_batched(_as_batch(h00), _as_batch(h01),
                                          torch.tensor([energy], dtype=torch.float64),
                                          NN=30, eps=eta)
    assert float(al_b[0]) == pytest.approx(al_s, rel=1e-10)
    assert float(ar_b[0]) == pytest.approx(ar_s, rel=1e-10)


def test_batch_converges_every_item_not_just_the_first():
    """Items at different energies converge at different rates.

    Breaking on the first item alone would leave the slower ones truncated, so
    the batched result must equal the one-at-a-time result for every energy.

    The ordering is deliberate and load-bearing: E = -20 sits far outside the
    on-site spectrum and converges in 4 iterations, while E = -0.2 is inside it
    and needs 14. Putting the fast one FIRST is what makes a break-on-item-0
    bug visible -- with a benign ordering this test passes either way.
    """
    h00, h01 = _blocks(4, 7)
    energies = np.array([-20.0, -0.2, 0.0, 0.35, 1.1])
    hb = torch.as_tensor(h00, dtype=torch.complex128).unsqueeze(0).repeat(len(energies), 1, 1)
    hp = torch.as_tensor(h01, dtype=torch.complex128).unsqueeze(0).repeat(len(energies), 1, 1)
    al_b, _ = _recursion_torch_batched(hb, hp, torch.as_tensor(energies), NN=30, eps=0.005)
    for i, energy in enumerate(energies):
        g_ref, _, _ = reference_surface_gf(h00, h01, float(energy), 0.005)
        assert float(al_b[i]) == pytest.approx(-np.trace(g_ref).imag / np.pi, rel=1e-6)
