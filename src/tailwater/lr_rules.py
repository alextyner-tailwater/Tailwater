"""Long-range best-practice rules: the steps the long-range report applies.

The long-range shift (charge-neutrality alignment smoothed over sigma = 2.5 A) is the base of every Hamiltonian; the steps here add
per-atom on-site shifts on top of it and are no-ops when their trigger is absent:

    smoother(atoms)                  S: Gaussian neighbour average (sigma 2.5 A, taper to 0 at 7.5 A, self included)
    stage1_shift(atoms, phi)         U = -S phi, re-referenced (see stage1_shift) -- what the local model builds in

Original module docstring:

lr_rules.py -- which long-range steps to apply to an unknown structure, and the oxygen-density dipole step (2026-11-23).

The long-range shift (smoothed charge-neutrality alignment, sigma 2.5 A) is always the base and is a no-op on a single material. This
module looks at a structure only (no Hamiltonian, no DFT), finds its layers, and returns the steps the best-practice guide
prescribes:

    segment_layers(atoms)            layers along the stacking axis: class (vacuum / metal / SiO2 / oxide / other), cations, extent
    oxygen_density_dipole(atoms)     per-atom shift (eV) of the Kita-Toriumi dipole at every SiO2 | oxide interface
    recommend(atoms)                 dict(layers, features, steps): the rule that applies and why

Oxygen-density dipole (post-processing on top of the long-range shift): at an interface between SiO2 and another oxide X the dipole scales
with the mismatch of the areal oxygen densities sigma = (N_O / V)^(2/3):
        c(SiO2) - c(X) = kappa * (sigma_X / sigma_SiO2 - rho0)
kappa = 1.6 eV (measured flat-band shifts: Al2O3 +0.57 V at ratio 1.37, Y2O3 -0.23 V at 0.86); rho0 = 1.14 is the ratio at
which the step vanishes (HfO2 on SiO2: the long-range shift already carries that lineup; 20 DFT cells with a SiO2 | oxide contact put the
zero crossing at 1.10). Nothing is fitted to the test stacks. The step is zero without a SiO2 | oxide interface (bulk, metals,
semiconductor pairs, oxide | oxide pairs without SiO2), so it is a no-op there.

    python lr_rules.py structure.extxyz [...]        prints the layers, the features and the recommended steps
"""
import sys
import numpy as np

NONMETAL = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Ge", "As", "Se", "Br", "Te", "I", "Sb"}
KAPPA, RHO0 = 1.6, 1.14
# areal oxygen density (N_O / V)^(2/3) relative to amorphous SiO2, from the bulk cells of the interface dataset
# (odens_table.py; amorphous melt-quench cells and the mean of the crystalline polymorphs). Used when a layer is too
# thin to measure its own density (< THICK_MIN A or < NO_MIN oxygen atoms): the in-cell estimate of such layers scatters
# by +-0.4 (0.9 .. 1.7 for the same a-SiO2 | a-HfO2 contact in 200-atom stacks).
SIGMA_TABLE = {  # cations: (amorphous, crystalline)
    ("Si",): (1.000, 1.107), ("Al",): (1.150, 1.449), ("Hf",): (1.126, 1.317), ("Zr",): (1.142, 1.292), ("Y",): (0.949, None),
    ("La",): (0.839, 0.947), ("Ti",): (1.133, 1.321), ("Ga",): (1.031, 1.247), ("Mg",): (None, 1.207), ("Sr",): (None, 0.806),
    ("Ba",): (None, 0.697), ("Ca",): (None, 0.931), ("Zn",): (None, 1.022), ("Sn",): (None, 1.223), ("Ge",): (None, 1.452),
    ("Be",): (None, 1.486), ("Hf", "Si"): (None, 1.342), ("Si", "Zr"): (None, 1.324), ("Al", "La"): (None, 1.245)}
THICK_MIN, NO_MIN = 9.0, 40
O_SHARED = True                                  # interface O atoms counted fractionally (by cation neighbours) in the layer densities
SINGLE = 0.03                                    # layering score below which a cell is one material


def _axis_profile(atoms, k, step=0.25):
    """(grid [m] in A along the normal of the plane spanned by the other two lattice vectors, height L, s [n] position of
    every atom along it)"""
    cell = np.asarray(atoms.cell); i, j = [x for x in range(3) if x != k]
    nrm = np.cross(cell[i], cell[j]); area = np.linalg.norm(nrm); L = abs(np.dot(cell[k], nrm)) / area
    s = (atoms.get_scaled_positions(wrap=True)[:, k] % 1.0) * L
    m = max(8, int(round(L / step)))
    return (np.arange(m) + 0.5) * L / m, L, s, area


FINE = 25                                         # fine bins per 0.25 A grid step (0.01 A): profiles cost O(atoms), not atoms x grid


def _fine_hist(grid, L, s, sym):
    """(elements, counts [len(grid) * FINE, n_el]) of the atoms in fine bins along the axis"""
    nb = len(grid) * FINE; b = np.minimum((s / L * nb).astype(np.int64), nb - 1)
    els = sorted(set(sym.tolist())); code = np.searchsorted(np.array(els), sym)
    return els, np.bincount(b * len(els) + code, minlength=nb * len(els)).reshape(nb, len(els)).astype(float)


def _window_counts(grid, L, s, sym, half):
    """element counts within +-half A of every grid point (periodic)"""
    els, H = _fine_hist(grid, L, s, sym); nb = len(H)
    w = min(int(round(half / (L / nb))), (nb - 1) // 2)
    cs = np.cumsum(np.concatenate([H, H, H], 0), 0); c = nb + np.arange(len(grid)) * FINE + FINE // 2
    return els, cs[c + w] - cs[c - w - 1]


def stacking_axis(atoms, sigma=2.0):
    """(axis, score) : the lattice direction along which the composition changes most; score = relative variance of the
    Gaussian-smoothed element densities (0 for a homogeneous cell)."""
    sym = np.array(atoms.get_chemical_symbols()); best = (2, 0.0)
    for k in range(3):
        grid, L, s, _ = _axis_profile(atoms, k)
        els, H = _fine_hist(grid, L, s, sym); nb = len(H)
        d = (np.arange(nb) + 0.0) * L / nb; d = np.minimum(d, L - d); ker = np.exp(-0.5 * (d / sigma) ** 2)
        rho = np.fft.irfft(np.fft.rfft(H, axis=0) * np.fft.rfft(ker)[:, None], n=nb, axis=0)[FINE // 2::FINE]
        sc = float(((rho - rho.mean(0)) ** 2).sum() / max((rho.mean(0) ** 2).sum() * len(grid), 1e-12))
        if sc > best[1]:
            best = (k, sc)
    return best


def _classify(els, cnt, dens_ref):
    """class and main cations of one window from its element counts"""
    tot = cnt.sum()
    if tot < 0.12 * dens_ref:
        return "vacuum", ()
    c = {e: n for e, n in zip(els, cnt) if n > 0 and e != "H"}
    heavy = sum(c.values())
    if heavy == 0:
        return "other", ()
    nO = c.get("O", 0.0); cat = {e: n for e, n in c.items() if e != "O"}
    main = tuple(sorted(e for e, n in cat.items() if n >= 0.15 * max(sum(cat.values()), 1e-9)))
    if nO >= 0.3 * heavy and cat:
        if main == ("Si",) and 1.5 <= nO / cat["Si"] <= 2.7:
            return "SiO2", main
        return "oxide", main
    if not any(e in NONMETAL for e in main):
        return "metal", main
    return "other", main


def segment_layers(atoms, axis=None, half=2.0, min_thick=3.5):
    """layers along the stacking axis. Returns dict(axis, score, L, area, layers=[dict(cls, cations, lo, hi, atoms)], layer_of
    [n] index of the layer of every atom (-1: none)). Windows of +-half A are classified by composition; segments thinner
    than min_thick (mixed interface windows) are absorbed by their neighbours; SiO2 and a sub-oxide of Si next to it are one
    SiO2 layer."""
    sym = np.array(atoms.get_chemical_symbols())
    k, score = stacking_axis(atoms) if axis is None else (axis, stacking_axis(atoms)[1])
    grid, L, s, area = _axis_profile(atoms, k); m = len(grid)
    els, cnt = _window_counts(grid, L, s, sym, half)
    dens_ref = float(np.sort(cnt.sum(1))[int(0.75 * m)])
    key = [_classify(els, c, dens_ref) for c in cnt]
    key = [("SiO2", ("Si",)) if kk == ("oxide", ("Si",)) else kk for kk in key]
    # runs of equal key (periodic)
    start = next((q for q in range(m) if key[q] != key[q - 1]), None)
    if start is None:
        lay = [dict(cls=key[0][0], cations=key[0][1], lo=0.0, hi=L, thick=L, atoms=np.arange(len(atoms)),
                    formula="".join(f"{e}{int((sym == e).sum())}" for e in sorted(set(sym))))]
        return dict(axis=k, score=score, L=L, area=area, layers=lay, layer_of=np.zeros(len(atoms), int), touch=[], vacuum=False, s=s)
    order = [(start + q) % m for q in range(m)]; runs = []
    for q in order:
        if runs and key[q] == runs[-1][0]:
            runs[-1][1].append(q)
        else:
            runs.append([key[q], [q]])
    dz = L / m
    changed = True
    while changed and len(runs) > 1:                                       # absorb thin runs (not vacuum) into the neighbours
        changed = False
        for r, (kk, idx) in enumerate(runs):
            if kk[0] != "vacuum" and len(idx) * dz < min_thick:
                a, b = runs[r - 1], runs[(r + 1) % len(runs)]
                if a is b or a is runs[r]:
                    break
                h = len(idx) // 2
                if a[0][0] == "vacuum" and b[0][0] != "vacuum":
                    b[1][:0] = idx
                elif b[0][0] == "vacuum" and a[0][0] != "vacuum":
                    a[1].extend(idx)
                else:
                    a[1].extend(idx[:h]); b[1][:0] = idx[h:]
                del runs[r]; changed = True
                break
        merged = []                                                        # join equal neighbours
        for kk, idx in runs:
            if merged and merged[-1][0] == kk:
                merged[-1][1].extend(idx)
            else:
                merged.append([kk, list(idx)])
        if len(merged) > 1 and merged[0][0] == merged[-1][0]:
            merged[0][1][:0] = merged[-1][1]; merged.pop()
        if len(merged) != len(runs):
            changed = True
        runs = merged
    cell_of = np.minimum((s / dz).astype(int), m - 1); run_of = np.full(m, -1)
    lay = []
    for kk, idx in runs:
        if kk[0] == "vacuum":
            continue
        run_of[idx] = len(lay)
        lay.append(dict(cls=kk[0], cations=kk[1], lo=float(grid[idx[0]] - 0.5 * dz), hi=float(grid[idx[-1]] + 0.5 * dz), n_cells=len(idx)))
    layer_of = run_of[cell_of]
    for q, l in enumerate(lay):
        l["atoms"] = np.where(layer_of == q)[0]; l["thick"] = l.pop("n_cells") * dz
        l["formula"] = "".join(f"{e}{int((sym[l['atoms']] == e).sum())}" for e in sorted(set(sym[l["atoms"]])))
    # neighbours: layer q touches q+1 unless vacuum lies between them
    touch = []
    for r in range(len(runs)):
        a, b = runs[r], runs[(r + 1) % len(runs)]
        if a[0][0] != "vacuum" and b[0][0] != "vacuum" and a is not b:
            touch.append((int(run_of[a[1][0]]), int(run_of[b[1][0]])))
    if len(lay) == 2 and len(touch) == 2:
        pass                                                               # periodic bilayer: two interfaces of the same pair
    return dict(axis=k, score=score, L=L, area=area, layers=lay, layer_of=layer_of, touch=touch, vacuum=any(kk[0] == "vacuum" for kk, _ in runs), s=s)


def _neighbors(atoms, rc):
    try:
        from matscipy.neighbours import neighbour_list
        return neighbour_list("ij", atoms, rc)
    except Exception:
        from ase.neighborlist import neighbor_list
        return neighbor_list("ij", atoms, rc)


def _oxide_members(atoms, seg, rc=2.7):
    """chemistry-based membership of the oxide layers: {layer index: atom indices}. A cation with >= 2 O neighbours (rc A)
    belongs to the nearest oxide layer that contains its element; an O atom belongs to the layer that owns most of its
    cation neighbours (ties: the layer it lies in). The atoms of two oxides interpenetrate over a few A at an interface, so
    a cut at a plane miscounts them; this does not. Vectorised: O(atoms)."""
    sym = np.array(atoms.get_chemical_symbols()); lay = seg["layers"]; L = seg["L"]; sc = seg["s"]; lo_of = seg["layer_of"]
    n = len(atoms); nl = len(lay)
    ox = [q for q, l in enumerate(lay) if l["cls"] in ("SiO2", "oxide")]
    i, j = _neighbors(atoms, rc); isO = sym == "O"
    nO = np.bincount(i[isO[j] & ~isO[i]], minlength=n)
    cat = ~isO & (sym != "H") & (nO >= 2)
    own = np.full(n, -1); best = np.full(n, np.inf); cand = np.full(n, -1)
    for q in ox:                                                           # nearest oxide layer that contains the cation's element
        l = lay[q]; d = (sc - l["lo"]) % L
        dq = np.where(d <= l["thick"], 0.0, np.minimum(d - l["thick"], L - d))
        upd = cat & np.isin(sym, list(l["cations"])) & (dq < best)
        best[upd] = dq[upd]; cand[upd] = q
    ok = cat & (best <= 3.0); own[ok] = cand[ok]
    e = isO[i] & (own[j] >= 0)                                             # votes of the cation neighbours (O atoms own nothing yet)
    if e.any():
        C = np.bincount(i[e] * nl + own[j[e]], minlength=n * nl).reshape(n, nl)
        cmax = C.max(1); rows = np.where(isO & (cmax > 0))[0]
        pick = C[rows].argmax(1); lo = lo_of[rows]
        keep = (lo >= 0) & (C[rows, np.maximum(lo, 0)] == cmax[rows])
        own[rows] = np.where(keep, lo, pick)
        seg["o_share"] = (rows, C[rows] / C[rows].sum(1, keepdims=True))   # an O bridging two oxides is shared by its cation neighbours
    else:
        seg["o_share"] = (np.zeros(0, int), np.zeros((0, nl)))
    return {q: np.where(own == q)[0] for q in ox}, own


def _o_density(atoms, seg, mem, own, q):
    """areal oxygen density (N_O / V)^(2/3) of oxide layer q: its member O atoms over the volume between the planes midway
    to the neighbouring layers' outermost atoms (a free surface: the layer's own outermost atom)"""
    sym = np.array(atoms.get_chemical_symbols()); L = seg["L"]; l = seg["layers"][q]; m = mem[q]
    if len(m) == 0:
        return None
    ctr = l["lo"] + 0.5 * l["thick"]; u = ((seg["s"] - ctr + 0.5 * L) % L) - 0.5 * L
    lo, hi = u[m].min(), u[m].max()
    rest = own != q
    below = rest & (u < lo + 1.0) & (u > lo - 6.0); above = rest & (u > hi - 1.0) & (u < hi + 6.0)
    b_lo = 0.5 * (lo + u[below].max()) if below.any() else lo
    b_hi = 0.5 * (hi + u[above].min()) if above.any() else hi
    n_o = float(seg["o_share"][1][:, q].sum()) if O_SHARED and "o_share" in seg else float((sym[m] == "O").sum())
    return float((n_o / (seg["area"] * max(b_hi - b_lo, 1e-6))) ** (2.0 / 3.0))


def oxygen_density_dipole(atoms, seg=None, kappa=KAPPA, rho0=RHO0, reference=None):
    """per-atom shift c [n] (eV, add to the on-site energies after the long-range shift; smooth it with the long-range smoother) of the
    oxygen-density dipole at every SiO2 | oxide interface, and the list of steps. Zero when there is no such interface.
    The levels of the layers follow from the interface steps by least squares (exact for an open stack); the gauge keeps
    `reference` (default: the first metal layer, else the thickest non-SiO2 layer) unshifted."""
    seg = seg or segment_layers(atoms); lay = seg["layers"]; sym = np.array(atoms.get_chemical_symbols())
    if seg["score"] < SINGLE or len({(l["cls"], l["cations"]) for l in lay}) <= 1 or not any(l["cls"] == "SiO2" for l in lay):
        return np.zeros(len(atoms)), []
    mem, own = _oxide_members(atoms, seg)
    sig = [_o_density(atoms, seg, mem, own, q) if l["cls"] in ("SiO2", "oxide") else None for q, l in enumerate(lay)]
    thick_ok = [l["cls"] in ("SiO2", "oxide") and l["thick"] >= THICK_MIN and int((sym[mem[q]] == "O").sum()) >= NO_MIN if q in mem else False for q, l in enumerate(lay)]

    def table(q):                                                          # amorphous entry first (thin deposited layers), else crystalline
        t = SIGMA_TABLE.get(tuple(lay[q]["cations"]))
        return None if t is None else (t[0] if t[0] is not None else t[1])
    steps = []
    for a, b in seg.get("touch", []):
        ca, cb = lay[a]["cls"], lay[b]["cls"]
        if {ca, cb} == {"SiO2", "oxide"} and sig[a] and sig[b]:
            s_, x_ = (a, b) if ca == "SiO2" else (b, a)
            if thick_ok[s_] and thick_ok[x_]:
                ratio, src = float(sig[x_] / sig[s_]), "measured"
            elif table(x_) is not None:
                ratio, src = float(table(x_)), "table"                         # relative to a-SiO2 = 1
            else:
                continue                                                      # thin layer of an oxide without a table entry: no step
            steps.append(dict(sio2=s_, oxide=x_, ratio=ratio, source=src, step=float(kappa * (ratio - rho0))))
    c = np.zeros(len(atoms))
    if not steps:
        return c, steps
    n = len(lay); A = np.zeros((len(steps) + 1, n)); y = np.zeros(len(steps) + 1)
    for q, st in enumerate(steps):                                          # level(SiO2) - level(X) = step
        A[q, st["sio2"]] = 1.0; A[q, st["oxide"]] = -1.0; y[q] = st["step"]
    # layers not tied by a step keep the level of the neighbour they touch (no other dipole is added)
    rows = [A, ]
    for a, b in seg.get("touch", []):
        if not any({a, b} == {st["sio2"], st["oxide"]} for st in steps):
            r = np.zeros((1, n)); r[0, a] = 1.0; r[0, b] = -1.0; rows.append(r)
    A2 = np.vstack(rows); y2 = np.concatenate([y, np.zeros(len(A2) - len(y))])
    lev = np.linalg.lstsq(A2, y2, rcond=None)[0]
    if reference is None:
        mets = [q for q, l in enumerate(lay) if l["cls"] == "metal"]
        cand = mets or [q for q, l in enumerate(lay) if l["cls"] != "SiO2"] or list(range(n))
        reference = mets[0] if mets else max(cand, key=lambda q: lay[q]["thick"])
    lev = lev - lev[reference]
    for q, l in enumerate(lay):
        c[l["atoms"]] = lev[q]
    c[own >= 0] = lev[own[own >= 0]]
    for st in steps:
        st["levels"] = [float(x) for x in lev]
    return c, steps


def recommend(atoms, seg=None):
    """the best-practice rule for this structure: dict(layers, features, steps [strings, in order], notes)."""
    seg = seg or segment_layers(atoms); lay = seg["layers"]; cls = [l["cls"] for l in lay]
    mats = {(l["cls"], l["cations"]) for l in lay}
    single = seg["score"] < SINGLE or len(mats) <= 1
    c, st = oxygen_density_dipole(atoms, seg)
    touch = seg.get("touch", [])
    feat = dict(single_material=bool(single), vacuum=bool(seg.get("vacuum", False)), n_layers=len(lay),
                metal_contact=any(("metal" in (cls[a], cls[b])) and cls[a] != cls[b] for a, b in touch),
                sio2_oxide_interfaces=len(st), oxide_oxide=any(cls[a] in ("SiO2", "oxide") and cls[b] in ("SiO2", "oxide") and lay[a]["cations"] != lay[b]["cations"] for a, b in touch),
                compound_layers=any(x in ("SiO2", "oxide", "other") and len(set(np.array(atoms.get_chemical_symbols())[l["atoms"]]) - {"H"}) > 1 for x, l in zip(cls, lay)))
    steps = ["long-range shift (smoothed, sigma 2.5 A)"]; notes = []
    if single and not feat["vacuum"]:
        notes.append("one material, no surface: the long-range shift is a no-op; nothing else applies")
    else:
        if feat["compound_layers"]:
            steps.append("polar-field step (tailwater.long_range): adds a field only where a layer carries bound charge")
        if st:
            steps.append("oxygen-density dipole at SiO2 | oxide interfaces: " + ", ".join(f"ratio {s['ratio']:.2f} ({s['source']}) -> {s['step']:+.2f} eV" for s in st))
        if feat["metal_contact"]:
            notes.append("metal contact: learned electrostatics head OFF (its offset labels at metal contacts are biased)")
        if feat["oxide_oxide"]:
            notes.append("oxide | oxide interface: abrupt polar terminations can carry dipoles of +-1.5 eV that no current step predicts; the result holds for compensated (annealed / amorphous) interfaces")
        notes.append("learned electrostatics head ensemble: OFF by default (see guide)")
    return dict(layers=lay, features=feat, steps=steps, notes=notes, kt_shift=c, kt_steps=st, seg=seg)



# ---------------------------------------------------------------- long-range smoother and the built-in shift
SIGMA_S1 = 2.5          # A, Gaussian width of the long-range neighbour average
RC_S1 = 7.5             # A, taper radius (the backbone graph's convolution cutoff)


def smoother(atoms, sigma=SIGMA_S1, rc=RC_S1):
    """Sparse row-normalised matrix S [n, n]: (S x)_i = sum_j w(r_ij) x_j / sum_j w(r_ij), w = exp(-r^2 / 2 sigma^2) *
    (1 - (r/rc)^2)^2 over every periodic image within rc, self included (the same smoother the model applies on
    its graph edges)."""
    import scipy.sparse as sp
    n = len(atoms)
    try:
        from matscipy.neighbours import neighbour_list
        i, j, d = neighbour_list("ijd", atoms, rc)
    except Exception:
        from ase.neighborlist import neighbor_list
        i, j, d = neighbor_list("ijd", atoms, rc)
    w = np.exp(-0.5 * (d / sigma) ** 2) * np.clip(1.0 - (d / rc) ** 2, 0.0, None) ** 2
    i = np.concatenate([i, np.arange(n)]); j = np.concatenate([j, np.arange(n)]); w = np.concatenate([w, np.ones(n)])
    S = sp.coo_matrix((w, (i, j)), shape=(n, n)).tocsr()
    S.sum_duplicates()
    return sp.diags(1.0 / np.asarray(S.sum(1)).ravel()) @ S


def stage1_shift(atoms, phi, sigma=SIGMA_S1, S=None, seg=None):
    """Built-in long-range shift: per-atom on-site shift U = -S phi minus one constant, and an info dict.

    The constant keeps the energy zero: U averages to zero over the metal layers when the cell has any (a metal pins
    E_F, which is the raw model's zero), else over all atoms. In one material S phi is uniform to ~0.1 meV, so U is
    zero there: the long-range shift is a no-op on bulk crystals and slabs of one material."""
    phi = np.asarray(phi, float)
    S = smoother(atoms, sigma) if S is None else S
    U = -(S @ phi)
    seg = seg or segment_layers(atoms)
    mets = [l for l in seg["layers"] if l["cls"] == "metal"] if seg["score"] >= SINGLE else []
    idx = np.concatenate([np.asarray(l["atoms"], int) for l in mets]) if mets else np.arange(len(phi))
    ref = float(U[idx].mean())
    U = U - ref
    return U, dict(sigma=float(sigma), reference="metal layers" if mets else "all atoms", constant=-ref,
                   spread=float(U.max() - U.min()) if len(U) else 0.0, single_material=bool(seg["score"] < SINGLE))
