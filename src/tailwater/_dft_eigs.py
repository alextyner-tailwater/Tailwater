"""DFT eigenvalues as fine-tuning targets: input files for a DFT run on a k-grid, and readers for its outputs.

Two ways in (the Fine-tune tab offers both):
  1. make_inputs(): a folder of structures -> one sub-folder per material with a Quantum ESPRESSO or VASP run that
     prints eigenvalues on a uniform k-grid (SCF, enough empty bands to cover the Tailwater basis), plus a README.
  2. read_folder(): the user's own outputs -> (structure, fractional k-points, eigenvalues on the Tailwater zero).
     Quantum ESPRESSO: <prefix>.xml / data-file-schema.xml (written by every pw.x run).
     VASP: vasprun.xml, or EIGENVAL + POSCAR/CONTCAR (+ OUTCAR for E-fermi and spin-orbit).

Conventions (they must match the model's H(R)):
  - k-points: fractional coordinates in the reciprocal basis of the structure's own lattice vectors.
  - spin: the Tailwater H is spinful (26 spinor slots per atom), so every eigenvalue holds one electron. A run without
    spin-orbit lists spin-degenerate bands once -> each is doubled; a spin-orbit (noncollinear) run is used as is; a
    spin-polarised run contributes both channels.
  - energy zero: the Tailwater zero -- the valence-band maximum of a gapped system, the Fermi level of a metal --
    decided from the electron count on the DFT's own k-set.
"""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
BOHR_A = 0.529177210903
GAP_MIN = 0.05                       # eV: a smaller gap on the DFT k-set counts as a metal


# =====================================================================================================================
# readers
# =====================================================================================================================
def read_qe_xml(path):
    """Quantum ESPRESSO data-file-schema.xml / <prefix>.xml (any pw.x calculation)."""
    import xml.etree.ElementTree as ET
    from pymatgen.core import Structure
    root = ET.parse(path).getroot()
    out = root.find("output")
    if out is None:
        raise ValueError(f"{path}: not a pw.x output XML (no <output>)")
    ast = out.find("atomic_structure")
    alat = float(ast.get("alat"))
    cell_b = np.array([[float(x) for x in ast.find(f"cell/{a}").text.split()] for a in ("a1", "a2", "a3")])
    species, pos = [], []
    for at in ast.find("atomic_positions").findall("atom"):
        species.append(re.sub(r"[^A-Za-z].*$", "", at.get("name")) or at.get("name"))
        pos.append([float(x) for x in at.text.split()])
    structure = Structure(cell_b * BOHR_A, species, np.asarray(pos) * BOHR_A, coords_are_cartesian=True)
    bs = out.find("band_structure")
    flag = lambda tag: (bs.findtext(tag) or "false").strip().lower() == "true"
    lsda, noncolin = flag("lsda"), flag("noncolin")
    nelec = float(bs.findtext("nelec"))
    ef = None
    for tag in ("fermi_energy", "highestOccupiedLevel"):
        if bs.findtext(tag):
            ef = float(bs.findtext(tag)) * HA_EV
            break
    if ef is None and bs.find("two_fermi_energies") is not None:
        ef = float(np.mean([float(x) for x in bs.findtext("two_fermi_energies").split()])) * HA_EV
    kc, eigs = [], []
    for ks in bs.findall("ks_energies"):
        kc.append([float(x) for x in ks.findtext("k_point").split()])
        eigs.append(np.array([float(x) for x in ks.findtext("eigenvalues").split()]) * HA_EV)
    a_alat = cell_b / alat                                    # k (2 pi / alat, cartesian) . a_i (alat) = fractional
    kfrac = np.asarray(kc) @ a_alat.T
    E = np.asarray(eigs)
    spin = "noncollinear" if noncolin else ("polarized" if lsda else "unpolarized")
    return dict(structure=structure, kfrac=kfrac, eigs=_spinor(E, spin), efermi=ef, nelec=nelec, spin=spin,
                code="Quantum ESPRESSO", file=str(path))


def read_vasprun(path):
    from pymatgen.io.vasp.outputs import Vasprun
    from pymatgen.electronic_structure.core import Spin
    vr = Vasprun(str(path), parse_dos=False, parse_projected_eigen=False, parse_potcar_file=False)
    p = vr.parameters
    noncol = bool(p.get("LNONCOLLINEAR") or p.get("LSORBIT"))
    pol = int(p.get("ISPIN", 1)) == 2 and not noncol
    up = vr.eigenvalues[Spin.up][..., 0]
    E = np.concatenate([up, vr.eigenvalues[Spin.down][..., 0]], axis=1) if pol else up
    spin = "noncollinear" if noncol else ("polarized" if pol else "unpolarized")
    return dict(structure=vr.final_structure, kfrac=np.asarray(vr.actual_kpoints, float), eigs=_spinor(E, spin),
                efermi=float(vr.efermi) if vr.efermi is not None else None, nelec=float(p.get("NELECT")),
                spin=spin, code="VASP", file=str(path))


def read_eigenval(path, poscar=None, outcar=None):
    """VASP EIGENVAL (+ POSCAR/CONTCAR for the cell, OUTCAR for E-fermi and spin-orbit)."""
    from pymatgen.core import Structure
    d = Path(path).parent
    poscar = poscar or next((str(d / n) for n in ("CONTCAR", "POSCAR") if (d / n).exists()), None)
    if poscar is None:
        raise ValueError(f"{path}: EIGENVAL needs a POSCAR or CONTCAR next to it")
    structure = Structure.from_file(poscar)
    lines = Path(path).read_text().splitlines()
    ispin = int(lines[0].split()[3])
    nelec, nk, nb = (int(float(x)) for x in lines[5].split()[:3])
    E, K, i = [], [], 6
    for _ in range(nk):
        while not lines[i].strip():
            i += 1
        K.append([float(x) for x in lines[i].split()[:3]])
        i += 1
        rows = [lines[i + j].split() for j in range(nb)]
        i += nb
        e = np.array([[float(r[1])] + ([float(r[2])] if ispin == 2 else []) for r in rows])
        E.append(e[:, 0] if ispin == 1 else np.concatenate([e[:, 0], e[:, 1]]))
    outcar = outcar or (str(d / "OUTCAR") if (d / "OUTCAR").exists() else None)
    ef, noncol = None, False
    if outcar:
        txt = Path(outcar).read_text(errors="ignore")
        m = re.findall(r"E-fermi\s*:\s*([-\d.]+)", txt)
        ef = float(m[-1]) if m else None
        noncol = bool(re.search(r"LNONCOLLINEAR\s*=\s*T", txt) or re.search(r"LSORBIT\s*=\s*T", txt))
    spin = "noncollinear" if noncol else ("polarized" if ispin == 2 else "unpolarized")
    return dict(structure=structure, kfrac=np.asarray(K), eigs=_spinor(np.asarray(E), spin), efermi=ef,
                nelec=float(nelec), spin=spin, code="VASP", file=str(path),
                note=None if outcar else "no OUTCAR: assumed no spin-orbit")


def _spinor(E, spin):
    """Eigenvalues per spinor state (one electron each), sorted per k."""
    E = np.repeat(E, 2, axis=1) if spin == "unpolarized" else E
    return np.sort(E, axis=1)


def find_output(folder):
    """The DFT output in a material folder (first match): vasprun.xml, a pw.x XML, or EIGENVAL."""
    d = Path(folder)
    for p in sorted(d.rglob("vasprun.xml")):
        return ("vasprun", p)
    for p in sorted(list(d.rglob("data-file-schema.xml")) + list(d.glob("*.xml")) + list(d.glob("*/*.xml"))):
        try:
            with open(p, "rb") as f:
                head = f.read(800).decode("utf-8", "ignore")
        except OSError:
            continue
        if "quantum-espresso" in head or "qes:espresso" in head:
            return ("qe", p)
    for p in sorted(d.rglob("EIGENVAL")):
        return ("eigenval", p)
    return (None, None)


def read_folder(folder):
    kind, p = find_output(folder)
    if kind is None:
        raise FileNotFoundError(f"{folder}: no vasprun.xml, pw.x XML (<prefix>.xml / data-file-schema.xml) or EIGENVAL")
    r = {"vasprun": read_vasprun, "qe": read_qe_xml, "eigenval": read_eigenval}[kind](p)
    return align(r)


def align(r):
    """Put the eigenvalues on the Tailwater zero: VBM for a gapped system, E_F for a metal (electron count on the
    DFT's own k-set; one electron per spinor state)."""
    E = r["eigs"]
    nocc = r["nelec"]
    gap, vbm, cbm = None, None, None
    if abs(nocc - round(nocc)) < 1e-3 and 0 < round(nocc) < E.shape[1]:
        n = int(round(nocc))
        vbm, cbm = float(E[:, n - 1].max()), float(E[:, n].min())
        gap = cbm - vbm
    if gap is not None and gap > GAP_MIN:
        zero, ref = vbm, "VBM"
    else:
        if r.get("efermi") is None:
            from scipy.optimize import brentq
            f = lambda mu: (E < mu).sum() / E.shape[0] - nocc
            r["efermi"] = brentq(f, E.min() - 1, E.max() + 1)
        zero, ref = float(r["efermi"]), "E_F"
    return dict(r, eigs=E - zero, zero_eV=zero, reference=ref, gap_eV=None if ref == "E_F" else round(gap, 4),
                nk=int(E.shape[0]), nb=int(E.shape[1]))


# =====================================================================================================================
# inputs for an eigenvalue run
# =====================================================================================================================
def kgrid_for(structure, density=30.0, vacuum_axes=()):
    """Monkhorst-Pack grid with ``|a_i| * n_i ~ density`` (A); 1 along vacuum axes."""
    L = structure.lattice.abc
    return [1 if i in vacuum_axes else max(1, int(np.ceil(density / L[i]))) for i in range(3)]


def make_inputs(structure, name, code="qe", soc=True,    # soc is always True from the app
                kgrid=None, density=30.0, ecutwfc=60, ecutrho=480, encut=520,
                pseudo_dir="./pseudo", extra_bands=0, vacuum_axes=()):
    """{filename: text} for one material: an SCF on a uniform grid that prints every band the Tailwater basis covers
    (+ `extra_bands` above it), so its output is a ready fine-tuning target."""
    from ._dft_inputs import wannier_recipe, _qe_struct_block
    _nwann, num_bands, _ = wannier_recipe(structure, soc=soc)    # Tailwater basis (spin counted) + buffer
    nbnd = int(num_bands) + int(extra_bands)
    kg = list(kgrid) if kgrid else kgrid_for(structure, density, vacuum_axes)
    if code == "qe":
        els, species, cell, pos = _qe_struct_block(structure)
        so = "  noncolin = .true.\n  lspinorb = .true.\n" if soc else ""
        scf = (f"&control\n  calculation = 'scf'\n  prefix = '{name}'\n  outdir = './out'\n  pseudo_dir = '{pseudo_dir}'\n/\n"
               f"&system\n  ibrav = 0\n  nat = {len(structure)}\n  ntyp = {len(els)}\n  ecutwfc = {ecutwfc}\n"
               f"  ecutrho = {ecutrho}\n  nbnd = {nbnd}\n  occupations = 'smearing'\n  smearing = 'cold'\n  degauss = 0.01\n{so}/\n"
               f"&electrons\n  conv_thr = 1e-9\n  mixing_beta = 0.3\n/\n{cell}\n\n{species}\n\n{pos}\n\n"
               f"K_POINTS automatic\n{kg[0]} {kg[1]} {kg[2]} 0 0 0\n")
        return {f"{name}.scf.in": scf}, dict(nbnd=nbnd, kgrid=kg)
    from pymatgen.io.vasp.inputs import Poscar, Kpoints
    incar = (f"SYSTEM = tailwater-eigenvalues\nENCUT = {encut}\nISMEAR = 0\nSIGMA = 0.05\nNBANDS = {nbnd}\n"
             f"EDIFF = 1E-7\nLWAVE = .FALSE.\nLCHARG = .FALSE.\n" + ("LSORBIT = .TRUE.\n" if soc else ""))
    return {"INCAR": incar, "POSCAR": Poscar(structure).get_str(), "KPOINTS": str(Kpoints.gamma_automatic(kg))}, \
        dict(nbnd=nbnd, kgrid=kg)


def readme(code, materials, opts):
    run = ("cd <material>; mpirun pw.x -in <material>.scf.in > <material>.scf.out\n"
           "  (the eigenvalues go to out/<material>.xml; nothing else is needed)") if code == "qe" else (
           "cd <material>; add your POTCAR (same element order as POSCAR); mpirun vasp_std (vasp_ncl with spin-orbit)\n"
           "  (the eigenvalues go to vasprun.xml)")
    return (f"Tailwater fine-tuning inputs: DFT eigenvalues on a k-grid ({'Quantum ESPRESSO' if code == 'qe' else 'VASP'})\n"
            f"{'=' * 72}\n\n{len(materials)} material(s), one folder each. Spin-orbit: {'on' if opts.get('soc') else 'off'}.\n"
            f"Each run is a single SCF on a uniform Monkhorst-Pack grid with enough empty bands to cover the Tailwater\n"
            f"basis (nbnd per folder in materials.csv).\n\nRun:\n  {run}\n\n"
            f"Then open Tailwater -> Fine-tune -> Training data -> 'DFT eigenvalues' and choose this folder (or any folder\n"
            f"whose sub-folders hold a run). Tailwater reads the structure, k-points, eigenvalues and Fermi level from the\n"
            f"output and aligns them to its own zero (VBM for gapped systems, E_F for metals).\n")
