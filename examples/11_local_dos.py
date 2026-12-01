"""Local density of states: which atoms, which orbitals, and where in space.

Runs on the sparse `wannier90_hr.npz` the API returns — no dense HDF5 anywhere.

    python 11_local_dos.py [wannier90_hr.npz] [meta.json]

Produces
    ldos_species.png   DOS split by species and shell
    ldos_map.png       per-atom weight at one energy (matplotlib 3D)
    ldos_slices.png    real-space field, three max-intensity projections
    ldos_sweep.png     per-atom maps across several energies
    ldos.cube          volumetric field + atoms  -> OVITO / VESTA / VMD
    ldos.xyz           per-atom property         -> OVITO colour coding

Viewing the cube in OVITO (GUI): File ▸ Load, pick `ldos.cube`, then add a
"Create isosurface" modifier and drag the level. The atoms come along with the
file, so you see the states sitting on the structure. The scripted route is at
the bottom of this file.
"""
import sys

import numpy as np

from tailwater import (SparseHR, ldos_map, ldos_sweep, ldos_volume, local_dos,
                       orbital_groups)

HR_NPZ = sys.argv[1] if len(sys.argv) > 1 else "outputs/wannier90_hr.npz"
META = sys.argv[2] if len(sys.argv) > 2 else None


def main():
    shr = SparseHR.load(HR_NPZ)
    active = None
    if META:
        import json
        active = json.load(open(META)).get("active_projections")
    print(f"{HR_NPZ}: {shr.num_wann} orbitals")

    # ---- 1. which species / shells carry the states ----------------------
    # Pass active_projections (from the response meta.json) so the V4 s2/p2
    # shells are identified; otherwise orbitals are resolved by their centres.
    groups = orbital_groups(HR_NPZ, by="species-shell", active_projections=active)
    print(groups)

    curves = local_dos(HR_NPZ, groups=groups, energies=(-10, 10), k_mesh=(6, 6, 6),
                       sigma=0.15)
    curves.figure.savefig("ldos_species.png", dpi=120)

    # The group curves sum to the total DOS — always worth checking.
    print(f"  sum of groups at E=0: {sum(v[len(v) // 2] for v in curves.ldos.values()):.3f}"
          f" vs total {curves.total[len(curves.total) // 2]:.3f} states/eV")

    # ---- 2. where, per atom, at one energy -------------------------------
    m = ldos_map(HR_NPZ, energy=0.0, width=0.2, k_mesh=(4, 4, 4),
                 active_projections=active)
    m.figure.savefig("ldos_map.png", dpi=120)
    m.to_xyz("ldos.xyz")

    # ---- 3. the real-space field -----------------------------------------
    # Each Wannier function is rendered as a Gaussian at its centre, weighted by
    # its spectral weight — a picture of where the states sit, not |psi(r)|^2.
    vol = ldos_volume(HR_NPZ, energy=0.0, width=0.2, k_mesh=(4, 4, 4),
                      sigma=0.6, ngrid=(64, 64, 64), active_projections=active)
    vol.figure.savefig("ldos_slices.png", dpi=120)
    vol.to_cube("ldos.cube")

    # ---- 4. how it moves with energy -------------------------------------
    _, fig = ldos_sweep(HR_NPZ, energies=(-4, -2, 0, 2), width=0.3, k_mesh=(4, 4, 4),
                        active_projections=active)
    fig.savefig("ldos_sweep.png", dpi=120)

    render_with_ovito("ldos.cube")


def render_with_ovito(cube_path: str, out_png: str = "ldos_ovito.png",
                      iso_fraction: float = 0.25):
    """Optional: render the cube with OVITO's Python API, if it is installed.

    Nothing else in tailwater imports OVITO — this is a convenience, and the
    matplotlib figures above are the dependency-free path.
    """
    try:
        from ovito.io import import_file
        from ovito.modifiers import CreateIsosurfaceModifier
        from ovito.vis import Viewport
    except ImportError:
        print("[ovito] not installed — skipping the rendered view. "
              "`pip install ovito` for it, or open ldos.cube in the OVITO GUI.")
        return None

    pipeline = import_file(cube_path)
    data = pipeline.compute()
    grid = data.grids["imported"] if "imported" in data.grids else next(iter(data.grids.values()))
    prop = next(iter(grid.keys()))
    level = float(iso_fraction * np.max(grid[prop]))
    pipeline.modifiers.append(CreateIsosurfaceModifier(
        operate_on=f"voxels:{grid.identifier}" if grid.identifier else "voxels:imported",
        property=prop, isolevel=level))
    pipeline.add_to_scene()
    vp = Viewport(type=Viewport.Type.Perspective, camera_dir=(-2, 1, -1))
    vp.zoom_all()
    vp.render_image(filename=out_png, size=(900, 700), renderer=None)
    print(f"[ovito] wrote {out_png} (isosurface at {level:.3g} states/eV/Å³)")
    return out_png


if __name__ == "__main__":
    main()
