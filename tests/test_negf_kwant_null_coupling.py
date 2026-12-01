"""kwant self-energy survives a layer coupling with near-zero singular values (the Si failure)."""
import numpy as np
import pytest

pytest.importorskip("kwant")
from tailwater import negf  # noqa: E402


def test_null_coupling_retry_keeps_integer_T(monkeypatch):
    rng = np.random.default_rng(0)
    n, dead = 12, 3
    q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    t = np.r_[-np.ones(n - dead), [-4e-7, -2e-7, -1e-7]]
    h00 = (q @ np.diag(np.full(n, 0.1)) @ q.conj().T)
    h01 = (q @ np.diag(t) @ q.conj().T)                 # n - dead live chains (bands 0.1 +- 2 eV), dead ones flat
    pot = negf.layer_potentials(3, 1, n)
    calls = []
    real = negf._drop_null_coupling
    monkeypatch.setattr(negf, "_drop_null_coupling", lambda h, rel=1e-5: calls.append(1) or real(h, rel))
    for e in (-1.3, -0.6, 0.45, 1.2):
        sl = negf.sigma_kwant(h00, h01, e, 0.0, "left")
        sr = negf.sigma_kwant(h00, h01, e, 0.0, "right")
        T = negf.transmission(h00, h01, pot, e, sl, sr)
        assert abs(T - (n - dead)) < 1e-4, (e, T)
