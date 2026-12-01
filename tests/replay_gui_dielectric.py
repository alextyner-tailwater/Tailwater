"""Replay a desktop-app Dielectric run folder through tailwater.dielectric, serving the run's own saved
Hamiltonians instead of the API. Used by test_dielectric.py (skipped when the folders are absent)."""
import json
from pathlib import Path

import numpy as np

from tailwater import SparseHR
from tailwater.phonons import GammaPhonons


def load_run(run_dir):
    run = Path(run_dir)
    g = np.load(run / "phonons" / "gamma.npz", allow_pickle=False)
    from pymatgen.core import Structure
    st = Structure(g["cell"], [str(s) for s in g["symbols"]], g["frac"])
    ph = GammaPhonons(g["cell"], g["frac"], [str(s) for s in g["symbols"]], g["masses"], g["freq_THz"], g["eigvec"])
    ref = json.loads((run / "dielectric.json").read_text())
    nk = int(np.load(run / "eps_inf_job.npz")["nk"])
    return st, ph, ref, nk


class SavedHamiltonians:
    """structure -> SparseHR from a run folder: H/base.npz for the base geometry, born/d<D>/a<r>_d<b>_<p|m>.npz for
    displaced ones (matched by which atom moved, along which axis, by how much)."""

    def __init__(self, run_dir, base_structure):
        self.run = Path(run_dir)
        self.base = base_structure
        self.calls = 0

    def __call__(self, st):
        self.calls += 1
        d = np.asarray(st.cart_coords) - np.asarray(self.base.cart_coords)
        if np.abs(d).max() < 1e-9:
            return SparseHR.load(str(self.run / "H" / "base.npz"))
        i, b = np.unravel_index(np.argmax(np.abs(d)), d.shape)
        D = abs(d[i, b])
        tag = f"a{i}_d{b}_{'p' if d[i, b] > 0 else 'm'}"
        return SparseHR.load(str(self.run / "born" / f"d{D:.2g}".rstrip("0").rstrip(".") / f"{tag}.npz"))
