"""Generate the DFT -> Wannier input files for a folder of structures, the way the Tailwater training data is made.

For each structure it writes a sub-folder with either a Quantum ESPRESSO or a VASP workflow plus the wannier90
`.win`, following the repo recipe:
  - spin-orbit (spinors), non-magnetic;
  - projections = the current model's basis per site (tailwater.model_projections): H/He: s; Z<=20: s,p;
    Z>=21: s,p,d; plus s' and p' on Cu-type elements and s' on Mo-type elements among metals (their plain s is the
    semicore s, s' the valence s). The extra shells go on a second projection line for the same site with a
    one-node radial function (r=2), right after its s/p/d line, so each atom's Wannier functions stay together in
    the model's order (s, p, d, s', p'). num_wann = 2 * (orbitals summed over atoms);
  - num_bands = num_wann + a disentanglement buffer (a base plus the per-element additions from
    update_wannier.py: +8 for Zn/Cd/Hg/Cu/Ag/Au/Ni/Pt/Pd/Co/Rh/Ir, +2 for Na/K/Mg/Ca);
  - frozen disentanglement window up to E_F + `froz_above` (default 0.5 eV); E_F is known only after the SCF,
    so the `.win` ships with a placeholder and a `set_fermi.py` helper patches it from the SCF output.

The orbital basis matches what the Tailwater H(R) is built in, so the resulting Wannier Hamiltonians are drop-in
fine-tuning targets.
"""
from __future__ import annotations

import numpy as np

# disentanglement band additions for elements with high-lying semicore/conduction states (update_wannier.py)
BANDS_ADD_8 = {"Zn", "Cd", "Hg", "Cu", "Ag", "Au", "Ni", "Pt", "Pd", "Co", "Rh", "Ir"}
BANDS_ADD_2 = {"Na", "K", "Mg", "Ca"}
ORB_COUNT = {"s": 1, "p": 3, "d": 5, "f": 7, "s2": 1, "p2": 3}
L_OF = {"s": 0, "p": 1, "d": 2, "f": 3, "s2": 0, "p2": 1}
EXTRA_SHELLS = ("s2", "p2")          # written with r=2 on their own line


def basis_label(proj):
    """['s', 'p', 'd', 's2'] -> "s p d s′" (for logs and the app)."""
    return " ".join({"s2": "s′", "p2": "p′"}.get(o, o) for o in proj)


def basis_summary(per_atom):
    """Distinct (element, shells) of a wannier_recipe per-atom list: "Mo: s p d s′ · O: s p"."""
    seen = []
    for el, _f, proj in per_atom:
        item = f"{el}: {basis_label(proj)}"
        if item not in seen:
            seen.append(item)
    return " · ".join(seen)


def wannier_recipe(structure, soc=True, base_buffer=12, basis="model"):
    """num_wann, num_bands and the per-atom projection list for a pymatgen Structure.

    basis="model" (default): the current model's basis, with s'/p' where the model has them
    (:func:`tailwater.model_projections`). basis="standard": s/p/d only (the pre-0.14 recipe)."""
    from .orbitals import default_projections_for_element, model_projections
    if basis not in ("model", "standard"):
        raise ValueError(f"basis must be 'model' or 'standard', not {basis!r}")
    shells = (model_projections(structure) if basis == "model"
              else [default_projections_for_element(site.specie.symbol) for site in structure])
    spin = 2 if soc else 1
    per_atom = []
    nwann = 0
    add = 0
    for site, proj in zip(structure, shells):
        el = site.specie.symbol
        proj = list(proj)
        per_atom.append((el, site.frac_coords, proj))
        nwann += spin * sum(ORB_COUNT[o] for o in proj)
        add += 8 if el in BANDS_ADD_8 else (2 if el in BANDS_ADD_2 else 0)
    num_bands = nwann + base_buffer + add
    return nwann, num_bands, per_atom


def _win(structure, soc, num_wann, num_bands, per_atom, mp_grid, froz_above, kpath=True):
    A = np.asarray(structure.lattice.matrix)
    lines = [f"num_wann = {num_wann}", f"num_bands = {num_bands}", f"spinors = {'.true.' if soc else '.false.'}",
             "guiding_centres = .true.", "use_ws_distance = .true.", "write_hr = .true.", "write_xyz = .true.",
             "search_shells = 100", "kmesh_tol = 1e-5", "conv_tol = 1e-10", "dis_conv_tol = 1e-10",
             "num_iter = 100", "dis_num_iter = 500", "dis_mix_ratio = 0.5",
             "# fermi_energy / dis_froz_max are set from the SCF by set_fermi.py "
             f"(dis_froz_max = E_F + {froz_above})",
             "fermi_energy = 0.0", "dis_froz_min = -500", "dis_froz_max = 0.0", ""]
    lines.append("begin projections")
    for el, f, proj in per_atom:
        site = f"f={f[0]:.8f},{f[1]:.8f},{f[2]:.8f}"
        main = [o for o in proj if o not in EXTRA_SHELLS]
        extra = [o for o in proj if o in EXTRA_SHELLS]
        lines.append(f"{site}:" + ";".join(f"l={L_OF[o]}" for o in main))
        if extra:               # s' / p': same site, one-node radial (r=2), straight after the s/p/d line
            lines.append(f"{site}:" + ";".join(f"l={L_OF[o]}" for o in extra) + ":r=2")
    lines += ["end projections", ""]
    lines.append("begin unit_cell_cart\nAngstrom")
    for v in A:
        lines.append(f"{v[0]:.10f} {v[1]:.10f} {v[2]:.10f}")
    lines.append("end unit_cell_cart\n")
    lines.append("begin atoms_frac")
    for site in structure:
        f = site.frac_coords
        lines.append(f"{site.specie.symbol}  {f[0]:.10f} {f[1]:.10f} {f[2]:.10f}")
    lines.append("end atoms_frac\n")
    lines.append(f"mp_grid = {mp_grid[0]} {mp_grid[1]} {mp_grid[2]}")
    if kpath:
        lines += _win_kpath(structure)
    return "\n".join(lines) + "\n"


def _win_kpath(structure):
    try:
        from .wannier_wizard import _seekpath_auto_path
        kp, labels, breaks = _seekpath_auto_path(structure, symprec=1e-3)
        clean = [(l.replace("$", "").replace("\\", "").replace("Gamma", "G") or "X") for l in labels]
        out = ["", "bands_plot = .true.", "begin kpoint_path"]
        for i in range(len(kp) - 1):
            if (i + 1) in breaks:
                continue
            a, b = kp[i], kp[i + 1]
            out.append(f"{clean[i]} {a[0]:.5f} {a[1]:.5f} {a[2]:.5f}  {clean[i + 1]} {b[0]:.5f} {b[1]:.5f} {b[2]:.5f}")
        out.append("end kpoint_path")
        return out
    except Exception:
        return []


def _qe_struct_block(structure, pseudo_suffix=".upf"):
    A = np.asarray(structure.lattice.matrix)
    els = []
    for site in structure:
        if site.specie.symbol not in els:
            els.append(site.specie.symbol)
    from pymatgen.core.periodic_table import Element
    sp = ["ATOMIC_SPECIES"]
    for el in els:
        sp.append(f"{el}  {Element(el).atomic_mass:.4f}  {el}{pseudo_suffix}")
    cell = ["CELL_PARAMETERS angstrom"] + [f"{v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in A]
    pos = ["ATOMIC_POSITIONS crystal"]
    for site in structure:
        f = site.frac_coords
        pos.append(f"{site.specie.symbol}  {f[0]:.10f} {f[1]:.10f} {f[2]:.10f}")
    return els, "\n".join(sp), "\n".join(cell), "\n".join(pos)


def _qe_inputs(structure, name, num_bands, scf_grid, nscf_grid, ecutwfc, ecutrho, pseudo_dir):
    els, species, cell, pos = _qe_struct_block(structure)
    nat, ntyp = len(structure), len(els)
    common = (f"  prefix = '{name}'\n  outdir = './out'\n  pseudo_dir = '{pseudo_dir}'\n")
    sys = (f"  ibrav = 0\n  nat = {nat}\n  ntyp = {ntyp}\n  ecutwfc = {ecutwfc}\n  ecutrho = {ecutrho}\n"
           f"  occupations = 'smearing'\n  smearing = 'cold'\n  degauss = 0.01\n  noncolin = .true.\n  lspinorb = .true.\n")
    scf = (f"&control\n  calculation = 'scf'\n{common}  tprnfor = .true.\n/\n&system\n{sys}/\n"
           f"&electrons\n  conv_thr = 1e-9\n  mixing_beta = 0.3\n/\n{cell}\n\n{species}\n\n{pos}\n\n"
           f"K_POINTS automatic\n{scf_grid[0]} {scf_grid[1]} {scf_grid[2]} 0 0 0\n")
    nscf = (f"&control\n  calculation = 'nscf'\n{common}/\n&system\n{sys}  nbnd = {num_bands}\n  nosym = .true.\n/\n"
            f"&electrons\n  conv_thr = 1e-9\n  mixing_beta = 0.3\n/\n{cell}\n\n{species}\n\n{pos}\n\n"
            f"K_POINTS crystal\n! replace with the Wannier k-list: `wannier90.x -pp {name}` then "
            f"`kmesh.pl {nscf_grid[0]} {nscf_grid[1]} {nscf_grid[2]}` (or the .nnkp k-points)\n")
    p2w = (f"&inputpp\n  outdir = './out'\n  prefix = '{name}'\n  seedname = '{name}'\n  spin_component = 'none'\n"
           f"  write_mmn = .true.\n  write_amn = .true.\n  write_unk = .false.\n/\n")
    return {f"{name}.scf.in": scf, f"{name}.nscf.in": nscf, f"{name}.pw2wan.in": p2w}


def _vasp_inputs(structure, num_bands, kgrid, encut, soc):
    from pymatgen.io.vasp.inputs import Poscar, Kpoints
    incar = ("SYSTEM = tailwater-wannier\nISMEAR = -5\nSIGMA = 0.05\nENCUT = %d\nNBANDS = %d\nEDIFF = 1E-7\n"
             "LWANNIER90 = .TRUE.\nLWRITE_UNK = .FALSE.\n%s" % (
                 encut, num_bands, "LSORBIT = .TRUE.\nISYM = -1\n" if soc else "ISYM = 0\n"))
    poscar = Poscar(structure).get_str()
    kpts = Kpoints.gamma_automatic(kgrid).__str__()
    return {"INCAR": incar, "POSCAR": poscar, "KPOINTS": kpts}


SET_FERMI = '''\
#!/usr/bin/env python3
"""After the SCF, set fermi_energy and dis_froz_max in every <name>.win from the SCF output.
  python set_fermi.py [froz_above_eV=0.5]
Run from the parent folder that holds the material sub-directories."""
import os, re, sys, glob
above = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
for d in sorted(x for x in os.listdir('.') if os.path.isdir(x)):
    outs = glob.glob(os.path.join(d, '*.scf.out')) + glob.glob(os.path.join(d, 'OUTCAR'))
    win = glob.glob(os.path.join(d, '*.win'))
    if not outs or not win:
        continue
    txt = open(outs[0]).read()
    m = re.findall(r'the Fermi energy is\\s+([-\\d.]+)', txt) or re.findall(r'E-fermi\\s*:\\s*([-\\d.]+)', txt)
    if not m:
        print(d, 'no Fermi energy found'); continue
    ef = float(m[-1])
    s = open(win[0]).read()
    s = re.sub(r'fermi_energy\\s*=.*', f'fermi_energy = {ef:.6f}', s)
    s = re.sub(r'dis_froz_max\\s*=.*', f'dis_froz_max = {ef + above:.6f}', s)
    open(win[0], 'w').write(s)
    print(d, 'E_F =', ef, '-> dis_froz_max', round(ef + above, 4))
'''


def readme(code, materials, opts):
    qe = code == "qe"
    steps = (["1. Set the pseudopotential directory in each `*.scf.in` / `*.nscf.in` (`pseudo_dir`) and make sure a "
              "fully-relativistic (SOC) UPF named `<El>.upf` exists for every element.",
              "2. `pw.x -in <name>.scf.in > <name>.scf.out`",
              "3. From the parent folder: `python set_fermi.py 0.5`  (fills fermi_energy and dis_froz_max from the SCF).",
              "4. `wannier90.x -pp <name>`  (writes the `.nnkp`).",
              "5. Put the `.nnkp` k-points into `<name>.nscf.in` (K_POINTS crystal), then "
              "`pw.x -in <name>.nscf.in > <name>.nscf.out`.",
              "6. `pw2wannier90.x -in <name>.pw2wan.in > <name>.pw2wan.out`",
              "7. `wannier90.x <name>`  ->  `<name>_hr.dat` (the fine-tuning target)."]
             if qe else
             ["1. Provide a SOC-capable POTCAR for each element (concatenate the per-element POTCARs in POSCAR order).",
              "2. Run VASP with these INCAR/POSCAR/KPOINTS; `LWANNIER90 = .TRUE.` writes `wannier90.win`/`.mmn`/`.amn`.",
              "3. From the parent folder: `python set_fermi.py 0.5`  (reads E-fermi from OUTCAR, sets the window).",
              "4. `wannier90.x wannier90`  ->  `wannier90_hr.dat`."])
    return ("# Tailwater fine-tuning: DFT -> Wannier inputs\n\n"
            f"Code: {'Quantum ESPRESSO' if qe else 'VASP'} · spin-orbit · non-magnetic · {len(materials)} materials.\n"
            f"Recipe: projections = the Tailwater model's basis per atom (SOC; s′/p′ lines with r=2 where the model "
            "has them), num_bands = num_wann + {opts['base_buffer']} + "
            "per-element disentanglement additions, frozen window up to E_F + "
            f"{opts['froz_above']} eV.\n\n"
            "Each sub-folder is one material. Run, per material:\n\n" + "\n".join(steps) +
            "\n\n`set_fermi.py` (in this folder) patches every `.win` after the SCF.\n\n"
            "## Materials\n\n" + "\n".join(f"- {m['name']}: {m['formula']}, {m['natoms']} atoms, "
                                           f"num_wann {m['num_wann']}, num_bands {m['num_bands']}"
                                           + (f", basis {m['basis']}" if m.get("basis") else "") for m in materials)
            + "\n")
