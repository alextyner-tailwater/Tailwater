"""Bulk DOS, surface Greens-function, and Fermi-arc analyses.

`BulkDOS` reads the sparse `wannier90_hr.npz` the API returns — the dense HDF5
exists only for small systems, so nothing should depend on it. So do
`SurfaceGreensFunction` and `FermiArcMap`: they build their Lopez-Sancho layer
blocks straight from the bulk H(R) and never construct a slab at all. Only
`SurfaceSpectralDensity` still needs a dense model (`as_tbmodels` converts),
because its KPM recursion wants the whole slab Hamiltonian. Each call returns a
typed Result with NumPy arrays AND matplotlib Figures.
"""

import numpy as np

from tailwater import (
    BulkDOS,
    FermiArcMap,
    SurfaceGreensFunction,
    SurfaceSpectralDensity,
    as_tbmodels,
)

HR_NPZ = "outputs/wannier90_hr.npz"


def main():
    # 1) Bulk DOS, in states/eV per cell — straight from the sparse model.
    #    method="auto" diagonalises exactly below ~4000 orbitals and switches to
    #    KPM above. The exact path integrates over the mesh tetrahedra, so there
    #    is no broadening to choose and a gap comes out empty; pass resolution=
    #    or sigma= if you would rather have a Gaussian-smeared curve at a stated
    #    width. run() prints the sum rule against num_wann.
    dos_result = BulkDOS(
        HR_NPZ, k_mesh=(8, 8, 8), energies=(-4.0, 4.0),
    ).run()
    dos_result.figure.savefig("bulk_dos.png")
    np.savez("bulk_dos.npz", **dos_result.as_dict())

    # Only SurfaceSpectralDensity needs a dense tbmodels model; the two
    # Lopez-Sancho calculators below read the sparse .npz directly.
    model = as_tbmodels(HR_NPZ)

    # 2) Surface spectral density along Γ→M→K→Γ (KPM, top + bottom)
    skpm = SurfaceSpectralDensity(
        model, surface=np.eye(3), LZ=5,
        energies=(-1.0, 1.0),
        k_path=[[0, 0.5, 0], [0, 0, 0], [0.333, 0.333, 0]],
        k_labels=["M", r"$\Gamma$", "K"],
        N_path=101, NC=2 ** 12, NV=4, device="cpu",
    ).run()
    skpm.figure_top   .savefig("surface_kpm_top.png")
    skpm.figure_bottom.savefig("surface_kpm_bottom.png")

    # 3) Surface Green's function (Lopez-Sancho).
    #    n_jobs=-1 parallelizes k-points across CPU cores — typical 3-10x
    #    speedup with no precision change. See docs/performance.rst.
    sgf = SurfaceGreensFunction(
        HR_NPZ, surface=np.eye(3),
        energies=np.linspace(-1.0, 1.0, 201),
        k_path=[[0, 0.5, 0], [0, 0, 0], [0.333, 0.333, 0]],
        k_labels=["M", r"$\Gamma$", "K"],
        N_path=101, thickness=6, NN=30, eps=0.005, device="cpu",
        n_jobs=-1,
    ).run()
    sgf.figure_top   .savefig("surface_gf_top.png")
    sgf.figure_bottom.savefig("surface_gf_bottom.png")
    np.savez("surface_gf.npz", **sgf.as_dict())

    # 4) 2D Fermi-arc map at E = 0 (also parallelized over the kx-ky grid).
    arc = FermiArcMap(
        HR_NPZ, surface=np.eye(3), energy=0.0,
        Nx=40, Ny=40, thickness=6, NN=30, eps=0.005, device="cpu",
        n_jobs=-1,
    ).run()
    arc.figure_top_interpolated.savefig("fermi_arc_top.png")
    arc.figure_bottom_interpolated.savefig("fermi_arc_bottom.png")


if __name__ == "__main__":
    main()
