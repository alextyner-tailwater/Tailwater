"""Transport & optics: WannierBerri calculators with Tailwater's setup, and KPM conductivity for big cells."""
import numpy as np

import tailwater as tw
from tailwater import transport as T

client = tw.Client()
fe = client.compute(tw.structure.read("Fe_bcc.cif"))
g = T.suggest_grid(fe, "ahc", structure="Fe_bcc.cif")        # the app's default grid / refinement
ahc = T.run_wannierberri(fe, "ahc", nk=g["nk"], adpt=g["adpt"], Efermi=np.linspace(-0.5, 0.5, 101))
ahc.plot(); print(ahc.data[50])                              # S/cm at E_F

si = client.compute(tw.structure.read("Si.cif"))
eps = T.run_wannierberri(si, "eps", nk=(24, 24, 24), omega=np.linspace(0.1, 6, 300), mu=0.5)
eps.plot(components=[(0, 0)])

# your own WannierBerri run, with the conversion done right (fractional centres, hops moved with them, spin op)
system = T.to_wannierberri(si)

big = client.compute(tw.structure.read("amorphous_Si_512.cif"))
sig = T.kpm_conductivity(big, kind="dc", nk=1, moments=2048, energies=(-1, 1, 201))
sig.plot()
