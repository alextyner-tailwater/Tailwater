"""Regression against the desktop app: replay its saved Dielectric runs (rutile with SCPH at 300 K, corundum)
through tailwater.dielectric using the run's own Hamiltonians, and require the app's numbers.

Slow (the WannierBerri eps_inf step takes minutes): runs only with TAILWATER_SLOW=1 and when the run folders exist.
"""
import os
from pathlib import Path

import numpy as np
import pytest

RUNS = {
    "rutile_scph": Path("~/Tailwater/TiO2_rutile/dielectric/20261120_194433").expanduser(),
    "corundum": Path("~/Tailwater/Al2O3_corundum/dielectric/20261120_200652").expanduser(),
}

pytestmark = pytest.mark.skipif(os.environ.get("TAILWATER_SLOW") != "1", reason="slow; set TAILWATER_SLOW=1")


@pytest.mark.parametrize("name", sorted(RUNS))
def test_replay_matches_app(name):
    run = RUNS[name]
    if not (run / "dielectric.json").exists():
        pytest.skip(f"{run} not on this machine")
    pytest.importorskip("wannierberri")
    from replay_gui_dielectric import SavedHamiltonians, load_run
    from tailwater import dielectric as D
    st, ph, ref, nk = load_run(run)
    r = D.static(st, SavedHamiltonians(run, st), phonons=ph, nk=nk, deltas=tuple(ref["settings"]["deltas"]))
    assert np.allclose(r.eps_inf, ref["eps_inf"], atol=2e-3)
    assert np.allclose(np.asarray(r.born.Z), np.asarray(ref["born"]), atol=2e-3)
    assert abs(100 * r.born.asr - ref["born_asr_pct"]) < 0.01
    assert np.allclose(r.eps_ionic, ref["eps_ionic"], rtol=1e-3, atol=1e-3)
