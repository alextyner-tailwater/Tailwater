"""Effective masses at the band edges and a Fermi surface (Band structure / Fermi surface tabs)."""
import tailwater as tw

client = tw.Client()
gaas = tw.Material.from_file("GaAs.cif", client=client)
gaas.compute()
print(gaas.effective_masses().summary())               # VBM/CBM, directional masses, mass tensor

cu = tw.Material.from_file("Cu.cif", client=client)
cu.compute()
fs = cu.fermi_surface(n=32, color="velocity")
fs.plot()
fs.to_bxsf("Cu.bxsf")                                   # open in XCrySDen / FermiSurfer
