"""DFT side of fine-tuning (Fine-tuning tab): write inputs, read eigenvalues, fine-tune the heads on them."""
import tailwater as tw
from tailwater import dft

dft.write_wannier_inputs("structures/", "dft_wannier/", code="qe")          # DFT -> Wannier targets
dft.write_eigenvalue_inputs("structures/", "dft_eigs/", code="vasp")         # eigenvalue targets (with SOC)
# ... run the DFT ...
r = dft.read_eigenvalues("dft_eigs/Si")
print(r["code"], r["reference"], r["gap_eV"])
client = tw.Client()
head = dft.finetune_on_dft("dft_eigs/", client, num_epochs=40, e_lo=-3, e_hi=3)
hr_ft = client.compute(tw.structure.read("structures/Si.cif"), head=head)  # served with your head
