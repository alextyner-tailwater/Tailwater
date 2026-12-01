"""Static Hubbard U on the d shells (Hubbard U tab): fixed-H0 mean field, corrected H(R) returned."""
import tailwater as tw
from tailwater import hubbard

mat = tw.Material.from_file("NiO_AFM.cif", client=tw.Client())
mat.compute()
print(hubbard.d_elements(mat.hr, mat.structure))
r = mat.hubbard({"Ni": 6.0}, seed="ferro", mesh=6)
print(r.summary())
mat.bands(which="hubbard").plot()
