"""Client + Material: one structure through the main analyses (Structure, Band structure, DOS tabs).

Credentials: set TAILWATER_USER / TAILWATER_PASSWORD, or run once:
    tailwater.Client.save_credentials("user", "password")
Every Hamiltonian is cached by content, so re-running this script spends no credits.
"""
import matplotlib.pyplot as plt

import tailwater as tw

client = tw.Client()                                   # the current Tailwater model; hop_threshold=-1.0 for the uncut H
mat = tw.Material.from_file("Si.cif", client=client, workdir="runs/Si", autosave=True)
print(mat.assess()["headline"])                        # does it need a long-range correction?

mat.compute()                                          # one API call -> mat.hr (SparseHR)
bands = mat.bands(project="element")                   # fat bands along the automatic path
print(bands.gap())
dos = mat.dos(mesh=16, project="shell")                # tetrahedron DOS with an s/p/d split
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
bands.plot(ax=ax[0]); dos.plot(ax=ax[1], emin=-6, emax=6)
fig.savefig("runs/Si/bands_dos.png", dpi=150)
