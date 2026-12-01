"""Auto long-range correction with the app's step-by-step report (Long-range panel)."""
import tailwater as tw
from tailwater.long_range_auto import auto, plan

client = tw.Client(return_long_range=True)                    # per-atom long-range values next to each H
atoms = tw.structure.read("Si_SiO2_interface.cif")
hr = client.compute(atoms)
print(plan(hr, atoms)["headline"])                            # what auto would do
res = auto(hr, atoms, latents=hr.meta.get("long_range_latents"))   # reports the built-in shift, adds dipole / polar steps
print(res.summary())
res.save("runs/Si_SiO2/long_range")
