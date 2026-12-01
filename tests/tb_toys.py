"""Small analytic tight-binding models (SparseHR) with known answers, shared by the tests."""
import numpy as np

from tailwater import SparseHR

NN = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]


def cubic_s(t=1.0, a=3.0, e0=0.0, nspin=1):
    """One s orbital per simple-cubic cell: E(k) = e0 - 2t (cos kx a + cos ky a + cos kz a).
    Band bottom at Gamma with m* = hbar^2 / (2 t a^2). ``nspin=2`` duplicates it (Kramers pair)."""
    rows, cols, Rs, vals = [], [], [], []
    for s in range(nspin):
        for R in NN:
            rows.append(s)
            cols.append(s)
            Rs.append(R)
            vals.append(-t)
    hr = SparseHR(nspin, np.full(nspin, e0), rows, cols, Rs, vals, cell=np.eye(3) * a,
                  positions=np.zeros((nspin, 3)))
    return hr


def cubic_semiconductor(delta=4.0, t=0.5, a=3.0):
    """Two orbitals at the same site, no mixing: conduction band delta - 2t sum cos, valence band -delta + 2t sum
    cos, shifted so the VBM (at Gamma) is E = 0. Direct gap 2 delta - 12 t at Gamma; m* = +-hbar^2/(2 t a^2)."""
    vbm = -delta + 6 * t
    rows, cols, Rs, vals = [], [], [], []
    for R in NN:
        rows += [0, 1]
        cols += [0, 1]
        Rs += [R, R]
        vals += [-t, +t]
    return SparseHR(2, np.array([delta - vbm, -delta - vbm]), rows, cols, Rs, vals, cell=np.eye(3) * a,
                    positions=np.zeros((2, 3)),
                    basis=[dict(element="X", slots=[0, 2])])


def chain_1d(t=1.0, a=2.5, vacuum=15.0, eps=0.0):
    """One orbital per cell along x; long cell vectors along y, z (a wire). E = eps - 2t cos(k a)."""
    return SparseHR(1, np.array([eps]), [0], [0], [(1, 0, 0)], [-t],
                    cell=np.diag([a, vacuum, vacuum]), positions=np.array([[0.0, vacuum / 2, vacuum / 2]]))


def ssh_chain(v=1.0, w=0.5, a=2.0, vacuum=15.0):
    """SSH dimer chain (two sites per cell along x), gapped with gap 2|v - w|. Zero = midgap (not shifted)."""
    return SparseHR(2, np.zeros(2), [0, 1], [1, 0], [(0, 0, 0), (1, 0, 0)], [v, w],
                    cell=np.diag([a, vacuum, vacuum]),
                    positions=np.array([[0.0, vacuum / 2, vacuum / 2], [a / 2, vacuum / 2, vacuum / 2]]))


def square_lattice(t=1.0, a=2.0, vacuum=15.0, mu=0.0):
    """2D square lattice (slab with vacuum along z): E = -mu - 2t (cos kx a + cos ky a)."""
    return SparseHR(1, np.array([-mu]), [0, 0], [0, 0], [(1, 0, 0), (0, 1, 0)], [-t, -t],
                    cell=np.diag([a, a, vacuum]), positions=np.array([[0, 0, vacuum / 2]]))


def haldane(t1=1.0, t2=0.15, phi=np.pi / 2, M=0.0, a=2.46, vacuum=15.0):
    """Haldane honeycomb model (Chern insulator for |M| < 3 sqrt(3) t2 sin phi): C = +-1, sigma_xy = C e^2/h."""
    a1 = np.array([a, 0, 0])
    a2 = np.array([a / 2, a * np.sqrt(3) / 2, 0])
    cell = np.array([a1, a2, [0, 0, vacuum]])
    pos = np.array([[0, 0, vacuum / 2], (a1 + a2) / 3 + [0, 0, vacuum / 2]])
    rows, cols, Rs, vals = [], [], [], []
    # NN A(0) -> B(1): B at R=0, R=-a1, R=-a2
    for R in [(0, 0, 0), (-1, 0, 0), (0, -1, 0)]:
        rows.append(0); cols.append(1); Rs.append(R); vals.append(t1)
    # NNN with phase: A sublattice +phi along (a1), (-a1+a2)... standard choice
    nnn = [(1, 0, 0), (-1, 1, 0), (0, -1, 0)]
    for R in nnn:
        rows.append(0); cols.append(0); Rs.append(R); vals.append(t2 * np.exp(1j * phi))
        rows.append(1); cols.append(1); Rs.append(R); vals.append(t2 * np.exp(-1j * phi))
    return SparseHR(2, np.array([M, -M]), rows, cols, Rs, vals, cell=cell, positions=pos)


def ase_cubic(a=3.0, symbol="Po"):
    from ase import Atoms
    return Atoms(symbol, cell=np.eye(3) * a, positions=[[0, 0, 0]], pbc=True)


# ------------------------------------------------------------------ geometry-dependent models (stand-ins for the API)
class GeometrySource:
    """structure -> SparseHR with one orbital per atom: on-site ``onsite[element]`` and hopping
    t(d) = -t0 * exp(-(d - d0) / lam) between atoms closer than ``cutoff`` (periodic images included).

    Orbital positions are the atoms' Cartesian positions as given (``wrap=True`` first wraps every atom into the
    cell, mimicking a backend that canonicalises its input). Counts calls."""

    def __init__(self, onsite, t0=1.0, d0=2.5, lam=0.5, cutoff=3.2, wrap=False):
        self.onsite, self.t0, self.d0, self.lam, self.cutoff, self.wrap = onsite, t0, d0, lam, cutoff, wrap
        self.calls = 0

    def __call__(self, structure):
        from tailwater.structure import to_ase
        self.calls += 1
        at = to_ase(structure).copy()
        if self.wrap:
            at.wrap(eps=1e-8)
        A = np.asarray(at.cell)
        pos = at.get_positions()
        frac = pos @ np.linalg.inv(A)
        rows, cols, Rs, vals = [], [], [], []
        n = len(at)
        rng = range(-2, 3)
        for i in range(n):
            for j in range(n):
                for R in [(a, b, c) for a in rng for b in rng for c in rng]:
                    if (i, j, R) == (i, i, (0, 0, 0)):
                        continue
                    d = np.linalg.norm((frac[j] + np.array(R) - frac[i]) @ A)
                    if d > self.cutoff:
                        continue
                    # keep one of each (i, j, R) / (j, i, -R) pair
                    key = (i, j, R)
                    mirror = (j, i, tuple(-x for x in R))
                    if mirror < key:
                        continue
                    rows.append(i); cols.append(j); Rs.append(R)
                    vals.append(-self.t0 * np.exp(-(d - self.d0) / self.lam))
        syms = at.get_chemical_symbols()
        return SparseHR(n, np.array([self.onsite[s] for s in syms]), rows, cols, np.array(Rs).reshape(-1, 3),
                        np.array(vals, complex), cell=A, positions=pos,
                        basis=[dict(element=s, slots=[0]) for s in syms])


def rocksalt_chain(a=5.0, vacuum=10.0):
    """Two-atom ionic 'chain' along x (A at 0, B at a/2) in a box: a gapped toy for Born charges."""
    from pymatgen.core import Lattice, Structure
    return Structure(Lattice(np.diag([a, vacuum, vacuum])), ["Na", "Cl"], [[0, 0.5, 0.5], [0.5, 0.5, 0.5]])


class SpringCalculator:
    """ASE calculator: pair springs E = sum_<ij> k/2 (r - r0)^2 + c/4 (r - r0)^4 for r < rcut (cubic-free, so the
    harmonic modes and the SCPH quartic are known)."""

    def __new__(cls, k=5.0, r0=2.5, c=0.0, rcut=3.0):
        shells = np.atleast_1d(np.asarray(r0, float))      # several shells: each bond relaxes to its nearest r0
        from ase.calculators.calculator import Calculator, all_changes

        class _Spring(Calculator):
            implemented_properties = ["energy", "forces", "free_energy"]

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                from ase.neighborlist import neighbor_list
                i, j, D = neighbor_list("ijD", self.atoms, rcut)
                r = np.linalg.norm(D, axis=1)
                req = shells[np.argmin(np.abs(r[:, None] - shells[None, :]), axis=1)]
                x = r - req
                e = 0.5 * (0.5 * k * x ** 2 + 0.25 * c * x ** 4).sum()           # each pair counted twice
                dEdr = k * x + c * x ** 3
                f = np.zeros((len(self.atoms), 3))
                g = (dEdr / r)[:, None] * D * 0.5
                np.add.at(f, i, g)
                np.add.at(f, j, -g)
                self.results = dict(energy=e, free_energy=e, forces=f)

        return _Spring()


def d_shell_cubic(t=0.3, a=3.0, element="Ni", crystal_field=(-0.6, -0.3, 0.0, 0.3, 0.6)):
    """One atom with a full 26-slot-basis d shell (slots 8..17 = 10 spinor d states; spatial outer, spin inner) in a
    simple-cubic cell: crystal-field-split d levels with nearest-neighbour hopping -t (spin-diagonal)."""
    nd = 10
    rows, cols, Rs, vals = [], [], [], []
    for o in range(nd):
        for R in NN:
            rows.append(o); cols.append(o); Rs.append(R); vals.append(-t)
    return SparseHR(nd, np.repeat(np.asarray(crystal_field, float), 2), rows, cols, Rs, vals, cell=np.eye(3) * a,
                    positions=np.zeros((nd, 3)), basis=[dict(element=element, slots=list(range(8, 18)))])
