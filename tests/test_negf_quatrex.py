"""QuaTrEx engine: small leads use the exact NEVP and agree with kwant (runs only where qttools is importable)."""
import os

import numpy as np
import pytest

os.environ.setdefault("QTX_ARRAY_MODULE", "numpy")
pytest.importorskip("qttools")
pytest.importorskip("kwant")

from tailwater import negf  # noqa: E402


def _lead(n, seed=1):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) * 0.3
    h00 = (a + a.T) / 2 + np.diag(rng.normal(size=n) * 0.5)
    h01 = -np.eye(n) + rng.normal(size=(n, n)) * 0.15
    return h00.astype(complex), h01.astype(complex)


@pytest.mark.parametrize("n", [2, 64])
def test_quatrex_matches_kwant_small_leads(n):
    h00, h01 = _lead(n)
    e = np.linspace(-1.0, 1.0, 3)
    u = np.zeros((4, n))
    msgs = []
    q = negf.scan([(h00, h01)], u, 0.0, 0.0, e, engine="quatrex", progress=msgs.append)
    k = negf.scan([(h00, h01)], u, 0.0, 0.0, e, engine="kwant", progress=lambda m: None)
    assert any("exact NEVP" in m for m in msgs)
    np.testing.assert_allclose(q["T"], k["T"], atol=1e-6)
    np.testing.assert_allclose(q["T"], q["T_rl"], atol=1e-6)
