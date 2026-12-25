"""Static dielectric constant, Born charges and SCPH for a soft-mode oxide (Dielectric tab).

Born charges cost 1 + 6 x (inequivalent atoms) x (displacements) Hamiltonians; check with dry_run first.
"""
import tailwater as tw
from tailwater import dielectric, mlip, phonons

client = tw.Client(hop_threshold=-1.0)                       # uncut H (every element kept)
# MACE-MH-1: non-commercial academic research only (https://github.com/gabor1/ASL). Otherwise use any other ASE calculator.
calc = mlip.mh1_calculator(head="matpes_r2scan")
atoms = tw.structure.read("TiO2_rutile.cif")

ph = phonons.gamma_phonons(atoms, calc, supercell=(3, 3, 4), relax="atoms")
ph300 = phonons.scph(ph, calc, T=300, below_cm=250)          # soft polar modes renormalised at 300 K
print(ph300.summary())

print(dielectric.born_charges(ph.structure(), client, dry_run=True))     # {'total': 27, 'new': 27, ...}
r = dielectric.static(ph.structure(), client, phonons=ph300, nk=12)
print(r.summary())
r.save("runs/TiO2/")                                          # opens in the app's Results panel

# Born charges only, at the input geometry
print(dielectric.born_charges(atoms, client).summary())
# closed-shell-cation oxides: the model's eps_inf is low; use experiment / DFPT instead
r2 = dielectric.static("Al2O3.cif", client, phonons=phonons.from_phonopy("phonopy_params.yaml"), eps_inf_override=3.07)
