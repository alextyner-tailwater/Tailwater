"""Electron-phonon coupling, lambda, Tc and rho(T) from finite-difference Hamiltonians (Phonons & e-ph tab).

Needs the UNCUT Hamiltonian (Client(hop_threshold=-1.0)); the run refuses cut ones.
"""
import tailwater as tw
from tailwater import eph, mlip

client = tw.Client(hop_threshold=-1.0)
al = tw.structure.read("Al.cif")
# MACE-MH-1: non-commercial academic research only (https://github.com/gabor1/ASL). Otherwise use any other ASE calculator.
calc = mlip.mh1_calculator(head="matpes_r2scan")
ph = eph.phonon_grids(al, calc)                               # q4/q8/q12/q16 grids, ~20 A supercell
print(eph.run(al, client, ph, dry_run=True))                 # API calls the plan needs
r = eph.run(al, client, ph, out_dir="runs/Al/eph")
print(r.summary()); r.plot_a2f()
print(r.rho(t_min=0, t_max=800, t_step=20))                   # new T range without recomputing
