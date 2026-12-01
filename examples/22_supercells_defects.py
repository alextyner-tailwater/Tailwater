"""Supercells, open boundaries and defects on the Hamiltonian itself (Supercell & defects tab).

Tiling, open boundaries, vacancies, on-site shifts and Anderson disorder are exact H(R) surgery (no API call);
substitutions and interstitials change the chemistry and need a new API call.
"""
import numpy as np

import tailwater as tw
from tailwater import finite

client = tw.Client()
g = tw.Material.from_file("graphene.cif", client=client)
g.compute()
ribbon = g.derive_supercell(np.diag([1, 12, 1]), open_axes=[1], vacuum=15.0)    # zigzag ribbon, exact
print(ribbon, ribbon.bands(path=[("Γ", [0, 0, 0]), ("X", [0.5, 0, 0])]).gap())

big = g.derive_supercell(np.diag([6, 6, 1]))
vac = big.derive_defects(remove=[0], anderson=dict(W=0.3, seed=1))              # vacancy + disorder
doped = big.derive_substitution(changes={0: "N"})                               # needs compute()
doped.compute()
print(doped.dos(mesh=[6, 6, 1]).electrons_below(0.0))
