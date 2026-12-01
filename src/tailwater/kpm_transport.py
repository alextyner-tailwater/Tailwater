"""Kernel-polynomial-method (KPM) conductivity for large Tailwater Hamiltonians.

Two quantities, both from ONE set of 2D Chebyshev moments of the current operator:
  * DC (Kubo-Greenwood) longitudinal conductivity  sigma_xx(E_F)   [S/cm, vs Fermi energy]
  * optical conductivity                            Re sigma_xx(w)  [S/cm, vs photon energy]

Why KPM: it never diagonalises H. The cost is O(num_moments * nnz) sparse mat-vecs with a
stochastic trace, so it scales to the large supercells (10^4-10^5 orbitals) where the
k-space Kubo path (WannierBerri) becomes too heavy. For such a system build ONE big
supercell H(R) and evaluate at k=Gamma (the supercell folds the BZ); for a small cell pass a
k-mesh. Benchmarked against WannierBerri OpticalConductivity on Bi2Se3 (agrees to <10% at
matched broadening; identical peak energy and insulating low-omega limit).

Velocity operator (periodic gauge, Wannier-centre convention, matching tbmodels/WannierBerri):
    vx(k)_ij = sum_R  i (R_cart + tau_j - tau_i)_x  H_ij(R) e^{i 2pi k.R}
built exactly parallel to SparseHR.Hk so the two operators share one convention.
"""
import numpy as np
import scipy.sparse as sp

from ._compat import trapezoid

HBAR_eVs = 6.582119569e-16
E_CHARGE = 1.602176634e-19
ANG = 1e-10
# single overall calibration against WannierBerri (Kubo two-time-ordering factor); see module benchmark.
_KUBO_FACTOR = 2.0


def hk_vk(hr, k, axis=0, sparse=False):
    """H(k) and vx(k) in the tbmodels / WannierBerri convention (validated against WannierBerri):
        H(k)  = sym( sum_hop vals e^{i2pi k.R} at (rows,cols) ) + diag(on_site)
        vx(k) = sym( sum_hop i (R_cart+tau_c-tau_r)_x vals e^{i2pi k.R} at (rows,cols) )
    where sym(M)=0.5(M+M^H). This matches model_from_npz()'s tbmodels build (one-way hop list that
    the symmetrisation completes), NOT SparseHR.Hk (which stores the conjugate explicitly)."""
    nw = hr.num_wann
    cell = np.asarray(hr.cell, float)
    tau = np.asarray(hr.positions, float)
    d = (hr.Rs @ cell + tau[hr.cols] - tau[hr.rows])[:, axis]
    ph = np.exp(2j * np.pi * (hr.Rs @ np.asarray(k, float)))
    hv, vv = hr.vals * ph, 1j * d * hr.vals * ph
    if sparse:
        H = sp.csr_matrix((hv, (hr.rows, hr.cols)), shape=(nw, nw))
        V = sp.csr_matrix((vv, (hr.rows, hr.cols)), shape=(nw, nw))
        H = 0.5 * (H + H.getH()) + sp.diags(hr.on_site.astype(complex), format="csr")
        V = 0.5 * (V + V.getH())
        return H.tocsr(), V.tocsr()
    H = np.zeros((nw, nw), complex); V = np.zeros((nw, nw), complex)
    np.add.at(H, (hr.rows, hr.cols), hv); np.add.at(V, (hr.rows, hr.cols), vv)
    H = 0.5 * (H + H.conj().T); V = 0.5 * (V + V.conj().T)
    H[np.diag_indices(nw)] += hr.on_site
    return H, V


def _kmesh(nk):
    a = (np.arange(nk) + 0.5) / nk
    return np.array([[x, y, z] for x in a for y in a for z in a])


def _cheb_stack(Htil, X, NC):
    D = X.shape[0]
    out = np.empty((D, NC), complex)
    t0 = X.astype(complex); t1 = Htil @ t0
    out[:, 0] = t0
    if NC > 1:
        out[:, 1] = t1
    for n in range(2, NC):
        t2 = 2 * (Htil @ t1) - t0
        out[:, n] = t2; t0, t1 = t1, t2
    return out


def _moments_block(Hk, vx, NC, a, b, probes, rng):
    """2D moments mu_mn = (1/R) sum_r <T_m(Htil) vx r | vx | T_n(Htil) r> for one k-block."""
    D = Hk.shape[0]
    if sp.issparse(Hk):
        Htil = (Hk - b * sp.eye(D, format="csr")) / a
    else:
        Htil = (Hk - b * np.eye(D)) / a
    if probes is None:                                     # exact trace (small systems)
        P = np.eye(D, dtype=complex); norm = 1.0
    else:
        P = np.exp(2j * np.pi * rng.random((D, probes))); norm = 1.0 / probes
    mu = np.zeros((NC, NC))
    for j in range(P.shape[1]):
        x = P[:, j]
        B = _cheb_stack(Htil, x, NC)                       # T_n(Htil) x
        A = _cheb_stack(Htil, vx @ x, NC)                  # T_m(Htil) vx x
        mu += (A.conj().T @ (vx @ B)).real
    return mu * norm


def _hm(NC, a, b, nE):
    """KPM delta kernels delta_m(E) on an energy grid (Jackson), shape (NC, nE), plus Egrid."""
    m = np.arange(NC)
    g = ((NC - m + 1) * np.cos(np.pi * m / (NC + 1)) +
         np.sin(np.pi * m / (NC + 1)) / np.tan(np.pi / (NC + 1))) / (NC + 1)
    Egrid = np.linspace(-a * 0.995 + b, a * 0.995 + b, nE)
    e = (Egrid - b) / a
    Tm = np.cos(np.outer(m, np.arccos(np.clip(e, -1, 1))))
    fac = (2.0 - (m == 0)) * g
    hm = (fac[:, None] * Tm) / (np.pi * a * np.sqrt(1 - e ** 2))[None, :]
    return hm, Egrid


def _lorentz_broaden(x, y, eta):
    if not eta:
        return y
    out = np.empty_like(y)
    for i, x0 in enumerate(x):
        k = (eta / np.pi) / ((x - x0) ** 2 + eta ** 2)
        out[i] = trapezoid(k * y, x) / trapezoid(k, x)
    return out


def conductivity(hr, kind="optical", nk=4, NC=1024, probes=None, axis=0,
                 omega=None, energies=None, mu_chem=0.0, eta=0.1, nE=3000, progress=None):
    """KPM conductivity for a SparseHR.

    kind="dc":      returns (E_grid, sigma_xx(E))   S/cm, Kubo-Greenwood vs Fermi energy
    kind="optical": returns (omega, Re sigma_xx(w)) S/cm at chemical potential mu_chem
    `probes`: None -> auto (exact trace up to 600 orbitals, else 12 stochastic vectors);
    0 -> exact trace; an int > 0 -> that many stochastic vectors.
    """
    nw = hr.num_wann
    if probes is None and nw > 600:
        probes = 12                                        # auto stochastic trace for big systems
    elif probes is not None and int(probes) <= 0:
        probes = None                                      # 0 = force the exact trace
    ks = _kmesh(nk)
    rng = np.random.default_rng(0)
    Vcell = abs(np.linalg.det(np.asarray(hr.cell, float))) * ANG ** 3
    # spectral bounds over the mesh (sparse extremal eigenvalues)
    import scipy.sparse.linalg as spla
    lo, hi = np.inf, -np.inf
    blocks = []
    use_sparse = nw > 400
    for k in ks:
        Hk, vx = hk_vk(hr, k, axis=axis, sparse=use_sparse)
        if not use_sparse:
            w = np.linalg.eigvalsh(Hk)
            lo, hi = min(lo, w[0]), max(hi, w[-1])
        else:
            lo = min(lo, float(spla.eigsh(Hk, k=1, which="SA", return_eigenvectors=False)[0]))
            hi = max(hi, float(spla.eigsh(Hk, k=1, which="LA", return_eigenvectors=False)[0]))
        blocks.append((Hk, vx))
    pad = 0.03 * (hi - lo) + 0.2
    a, b = (hi - lo) / 2 + pad, (hi + lo) / 2
    # moments (summed over k)
    mu = np.zeros((NC, NC))
    for i, (Hk, vx) in enumerate(blocks):
        mu += _moments_block(Hk, vx, NC, a, b, probes, rng)
        if progress:
            progress(f"KPM moments: k-point {i + 1}/{len(blocks)}")
    pref = _KUBO_FACTOR * np.pi * E_CHARGE ** 2 / (HBAR_eVs * E_CHARGE) / Vcell / len(blocks) * ANG ** 2 / 100.0
    hm, Egrid = _hm(NC, a, b, nE)
    G = mu @ hm                                            # G_m(E') = sum_n mu_mn hn(E')
    if kind == "dc":
        # Kubo-Greenwood DC is the omega->0 limit of the optical conductivity: at T=0,
        # [f(E)-f(E+w)]/w -> delta(E-E_F), so sigma_xx(E_F) = pref * sum_mn mu_mn hm(E_F) hn(E_F)
        # with the SAME prefactor as the optical path (no extra hbar).
        E = np.linspace(energies[0], energies[1], int(energies[2])) if energies is not None \
            else np.linspace(-2, 2, 201)
        hmE = np.array([np.interp(E, Egrid, hm[mm]) for mm in range(NC)])     # (NC, nEf)
        GE = np.array([np.interp(E, Egrid, G[mm]) for mm in range(NC)])
        sig = pref * (hmE * GE).sum(axis=0)
        return E, _lorentz_broaden(E, sig, eta) if eta else sig
    # optical
    om = np.asarray(omega) if omega is not None else np.linspace(0.05, 6.0, 300)
    occ = (Egrid < mu_chem).astype(float)
    sig = np.zeros_like(om)
    for wi, w in enumerate(om):
        Ew = Egrid + w
        Gs = np.empty_like(G)
        for mm in range(NC):
            Gs[mm] = np.interp(Ew, Egrid, G[mm], left=0.0, right=0.0)
        S = (hm * Gs).sum(axis=0)
        fEw = np.interp(Ew, Egrid, occ, left=1.0, right=0.0)
        sig[wi] = trapezoid((occ - fEw) * S, Egrid) / max(w, 1e-9)
    sig = sig * pref
    return om, _lorentz_broaden(om, sig, max(0.0, eta - np.pi * a / NC)) if eta else sig
