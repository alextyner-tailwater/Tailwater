"""COHP / COOP chemical-bonding analysis from a Tailwater Hamiltonian.

`tailwater.cohp` computes the crystal-orbital Hamilton population (COHP, the
bonding analogue of the DOS) and projected DOS directly from a predicted H(R) --
no DFT, no Wannier90, no LOBSTER. It is the Wannier-function analogue of the
WOHP/WOBI descriptors (cf. the pengwann package), but uses the *full complex*
Hamiltonian, so it stays correct for Tailwater's spin-orbit (spinor) basis where
the hopping has a non-trivial imaginary part.

Conventions: E_F = 0 (Tailwater reference); COHP is Dronskowski-signed, so
bonding states are negative and ICOHP (the integral to E_F) is negative for a
net-bonding bond -- directly comparable to LOBSTER ICOHP tables. `.plot()` shows
-COHP (bonding upward), the usual presentation.
"""

from pymatgen.core import Structure, Lattice

from tailwater import tw_api_call, cohp


def main(user, password):
    # 1. a structure (zinc-blende SiC here)
    a = 4.358
    latt = Lattice([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]])
    sic = Structure(latt, ["Si", "C"], [[0, 0, 0], [0.25, 0.25, 0.25]])

    # 2. predict H(R)  (sparse .npz carries cell + per-orbital positions)
    paths = tw_api_call(sic, user, password, "./out", "SiC", output_format="sparse")

    # 3. bonding analysis -- geometry (atoms, bonds, orbital->atom map) is read
    #    straight from the Hamiltonian; pass the structure only for element labels.
    res = cohp(paths["npz"], sic)

    res.summary()
    #   -> per-atom populations (charge transfer), and for each nearest-neighbour
    #      bond: distance, multiplicity, ICOHP (eV) and a Wannier bond-order proxy.

    res.plot(savepath="SiC_cohp.png")                        # pDOS + -COHP
    res.plot(orbital=True, savepath="SiC_cohp_orbital.png")  # s/p/d-resolved COHP
    res.plot(quantity="wobi", orbital=True,                  # WOBI / bond index
             savepath="SiC_wobi_orbital.png")

    # programmatic access: COHP (ICOHP, bonding<0) and WOBI (bond order, >0)
    for b in res.bonds:
        print(f"{b.label:10s} d={b.distance:.2f} A  ICOHP={b.icohp:+.3f} eV  "
              f"bond order={b.bond_order:.3f}")
        # orbital (s/p/d) breakdown of the bond
        for (si, sj), v in sorted(b.icohp_by_shell.items(), key=lambda kv: kv[1]):
            print(f"      ICOHP {si}-{sj}: {v:+.3f} eV   "
                  f"WOBI {si}-{sj}: {b.bond_order_by_shell.get((si, sj), 0.0):.3f}")

    # orbital-resolved projected DOS is in res.pdos_species_orbital, e.g. "Si:p"

    # analyse a specific bond or a longer-range contact explicitly:
    #   res = cohp(paths["npz"], sic, bonds=[(0, 1)])          # atoms 0-1, nearest image
    #   res = cohp(paths["npz"], sic, bonds=[(0, 1, (1, 0, 0))])  # a specific cell
    #   res = cohp(paths["npz"], sic, cutoff=3.0)              # all contacts < 3 A

    # To reproduce the (approximate) pengwann WOHP that keeps only Re(H):
    #   res_real = cohp(paths["npz"], sic, method="real")
    return res


if __name__ == "__main__":
    import os
    main(os.environ["TAILWATER_USER"], os.environ["TAILWATER_PASSWORD"])
