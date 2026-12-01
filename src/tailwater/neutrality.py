"""Screened charge-neutrality steps for :class:`tailwater.lineup.ZeroFieldLineup` (``steps="neutrality"``).

A local model such as Tailwater V4 predicts each material's bands well but places neighbouring materials on nearly
the same energy zero (its training convention), so interface steps read from the model come out compressed. This
module replaces the step at every interface A|B by

    VB_B - VB_A = N_AB + S_AB * D_AB

* ``N_AB = (VBM - E_BP)_B - (VBM - E_BP)_A`` -- charge-neutrality (branch-point) alignment of the two layer
  interiors (Tersoff; Moench/Schleife branch point: mean of the top 2 valence and the bottom 1 conduction states per
  atom pair), read from the eigenstates projected onto each interior, so it works for amorphous layers too;
* ``D_AB = E_BP(B side of the interface zone) - E_BP(A side)`` -- the model's own neutrality-level mismatch where it
  sees both materials on one energy zero (the interface dipole the model predicts beyond neutrality alignment);
* ``S_AB = 1 / (1 + 0.1 (eps - 1)^2)`` (Moench's pinning law) with ``eps`` the harmonic mean of the two layers'
  clamped-ion dielectric constants (the dipole field runs through both in series), computed in situ from the model
  by a layer-resolved tight-binding Kubo sum. Next to a metal, ``N`` pins the metal's Fermi level at the insulator's
  neutrality level and ``S`` is the insulator's.

Everything comes from the model's own Hamiltonian; no external band offsets, gaps or dielectric constants."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

E2 = 14.399645          # e^2 in eV*A

#: valence electrons per element in the Tailwater pseudo-atomic basis (ONCVPSP FR set used for the training data)
ZVAL = {'Ag': 19, 'Al': 3, 'Ar': 8, 'As': 15, 'Au': 19, 'B': 3, 'Ba': 10, 'Be': 4, 'Bi': 15, 'Br': 7, 'C': 4, 'Ca': 10,
        'Cd': 20, 'Cl': 7, 'Co': 17, 'Cr': 14, 'Cs': 9, 'Cu': 19, 'F': 7, 'Fe': 16, 'Ga': 13, 'Ge': 14, 'H': 1, 'He': 2,
        'Hf': 12, 'Hg': 20, 'Ho': 11, 'I': 7, 'In': 13, 'Ir': 17, 'K': 9, 'Kr': 8, 'La': 11, 'Li': 3, 'Lu': 11, 'Mg': 10,
        'Mn': 15, 'Mo': 14, 'N': 5, 'Na': 9, 'Nb': 13, 'Ne': 8, 'Ni': 18, 'O': 6, 'Os': 16, 'P': 5, 'Pb': 14, 'Pd': 18,
        'Po': 16, 'Pr': 11, 'Pt': 18, 'Rb': 9, 'Re': 15, 'Rh': 17, 'Rn': 18, 'Ru': 16, 'S': 6, 'Sb': 15, 'Sc': 11,
        'Se': 16, 'Si': 4, 'Sn': 14, 'Sr': 10, 'Ta': 13, 'Tc': 15, 'Te': 16, 'Ti': 12, 'Tl': 13, 'V': 13, 'W': 14,
        'Xe': 8, 'Y': 11, 'Zn': 20, 'Zr': 12}
#: s,p valence electrons (plasma frequency of the Penn fallback for eps)
NSP = dict(H=1, Li=1, Be=2, B=3, C=4, N=5, O=6, F=7, Na=1, Mg=2, Al=3, Si=4, P=5, S=6, Cl=7, K=1, Ca=2, Sc=3, Ti=4,
           V=5, Cr=6, Mn=7, Fe=8, Co=9, Ni=10, Cu=11, Zn=2, Ga=3, Ge=4, As=5, Se=6, Br=7, Sr=2, Y=3, Zr=4, Nb=5, Mo=6,
           Ru=8, Rh=9, Pd=10, Ag=11, Cd=2, In=3, Sn=4, Sb=5, Te=6, I=7, Ba=2, La=3, Hf=4, Ta=5, W=6, Re=7, Os=8, Ir=9,
           Pt=10, Au=11, Hg=2, Tl=3, Pb=4, Bi=5)


def moench_S(eps: float) -> float:
    """Moench's empirical pinning factor S(eps_inf) = 1 / (1 + 0.1 (eps_inf - 1)^2)."""
    return 1.0 / (1.0 + 0.1 * (eps - 1.0) ** 2)


def _conv1(hr):
    cell = np.asarray(hr.cell, float)
    pos = np.asarray(hr.positions, float)
    return cell, hr.Rs @ cell + pos[hr.cols] - pos[hr.rows]


def fermi_level(hr, kpts, n_occ, device="numpy"):
    """Global Fermi level from the electron count over the k-mesh (midpoint between the last filled and the first
    empty state of the whole mesh): correct for metals and for layers whose bands cross a metal's Fermi level, and
    in the gap for an insulator."""
    if device != "numpy":
        import torch
        dev = torch.device(device)
        ev = [torch.linalg.eigvalsh(torch.from_numpy(hr.Hk(k).toarray()).to(dev)).cpu().numpy() for k in kpts]
    else:
        ev = [hr.eigvals_grid([k])[0] for k in kpts]
    allE = np.sort(np.concatenate(ev))
    nfill = int(n_occ) * len(kpts)
    return float(0.5 * (allE[nfill - 1] + allE[min(nfill, len(allE) - 1)]))


def _gap_near(E, e0, w):
    """Widest gap between consecutive sorted levels ``E`` near ``e0``: the levels within +-w of e0 plus the nearest
    one beyond each end of that window, so a wide gap reaching past the window still counts."""
    i0, i1 = np.searchsorted(E, [e0 - w, e0 + w])
    sub = E[max(i0 - 1, 0):min(i1 + 1, len(E))]
    if len(sub) < 2:
        return float(E[0]), float(E[-1])
    k = int(np.argmax(np.diff(sub)))
    return float(sub[k]), float(sub[k + 1])


def _kubo_sv(w, v, no, dHs, metal, de_min, torch=None):
    """Per occupied state (the lowest ``no`` of this k): sum over empty states of 2 |<c|dH_a|v>|^2 / (E_c - E_v)^3,
    averaged over the two in-plane directions; transitions closer than ``de_min`` and into metal states excluded."""
    if torch is not None:
        vo, vc = v[:, :no], v[:, no:]
        de = w[no:][:, None] - w[:no][None, :]
        keep = (1.0 - (vc.abs() ** 2).T @ metal)[:, None] * (de > de_min).to(torch.float64)
        s = torch.zeros(no, dtype=torch.float64, device=w.device)
        for dH in dHs:
            M = vc.conj().T @ dH @ vo
            s += (keep * 2 * M.abs() ** 2 / de ** 3).sum(0)
        return s.cpu().numpy() / 2
    vo, vc = v[:, :no], v[:, no:]
    de = w[no:][:, None] - w[:no][None, :]
    keep = (1.0 - (np.abs(vc) ** 2).T @ metal)[:, None] * (de > de_min)
    sv = np.zeros(no)
    for dH in dHs:
        M = vc.conj().T @ dH @ vo
        sv += (keep * 2 * np.abs(M) ** 2 / de ** 3).sum(0)
    return sv / 2


def group_levels(hr, atom_of_orb, symbols, groups, kpts, n_occ=None, device="numpy", eps_groups=(), volumes=None,
                 metal_atoms=(), thr=1.0, nv_per_atom=2.0, nc_per_atom=1.0, de_min=0.5, e_f=None, edge_window=2.0,
                 split=None, eps_split=None):
    """One pass over the k-mesh. Per group: VBM/CBM, the branch point E_BP = (E_v + E_c)/2 from the projected
    spectrum, and for groups in ``eps_groups`` the in-plane clamped-ion eps from the Kubo sum (transitions apportioned
    by the weight of their valence state; near-zero and metal-bound transitions excluded). Energies in the model's
    gauge.

    VBM/CBM are the band edges of the group's own states, those with at least ``thr`` times their even share of weight
    on the group. They are read on either side of the global Fermi level when that gap contains the group's branch
    point. When E_F cuts through one of the group's bands instead (a thin film whose band edge sits at E_F), the widest
    gap among those states within ``edge_window`` eV of the branch point is taken (``edges`` = "fermi_split" |
    "gap_search").

    ``split`` : {group: energy} reads that group entirely with its own occupied/empty split at this energy (its midgap)
    instead of the global Fermi level: edges, branch point and Kubo sum (``edges`` = "own_split"). For a layer whose
    band the global E_F cuts, the global split would count its band-edge states as empty and pull its branch point
    into the band.
    ``eps_split`` : {group: energy} splits only that group's Kubo sum at its own energy (overrides ``split`` there);
    the global split counts other layers' states inside the group's gap as empty final states."""
    symbols = np.asarray(symbols)
    n_occ = int(round(sum(ZVAL[s] for s in symbols))) if n_occ is None else int(n_occ)
    names = list(groups)
    nw = hr.num_wann
    G = np.zeros((nw, len(names)))
    for j, nm in enumerate(names):
        G[np.isin(atom_of_orb, groups[nm]), j] = 1.0
    share = np.maximum(G.sum(0) / nw, 1e-12)
    want_eps = [names.index(g) for g in eps_groups if g in names]
    metal_orb = np.isin(atom_of_orb, np.asarray(metal_atoms, int)).astype(float)
    cell, dvec = _conv1(hr) if want_eps else (None, None)
    torch = None
    if device != "numpy":
        import torch as _t
        torch = _t
        dev = torch.device(device)
        Gt = torch.from_numpy(G).to(dev)
        Mt = torch.from_numpy(metal_orb).to(dev)
    if e_f is None:
        e_f = fermi_level(hr, kpts, n_occ, device)
    occE, occW, empE, empW = [], [], [], []
    own = [[] for _ in names]                               # energies of each group's own states (rel >= thr)
    vbm = np.full(len(names), -np.inf)
    cbm = np.full(len(names), np.inf)
    chi = np.zeros(len(names))
    for k in kpts:
        if want_eps:
            kc = 2 * np.pi * np.linalg.solve(cell, np.asarray(k, float))
            ph = np.exp(1j * dvec @ kc) * hr.vals
            H = sp.coo_matrix((ph, (hr.rows, hr.cols)), shape=(nw, nw)).toarray()
            H = H + H.conj().T + np.diag(np.asarray(hr.on_site, float))
        else:
            H = hr.Hk(k).toarray()
        if torch is not None:
            w, v = torch.linalg.eigh(torch.from_numpy(H).to(dev))
            P = v.abs() ** 2
            Wk = (P.T @ Gt).cpu().numpy()
            wn = w.cpu().numpy()
        else:
            w, v = np.linalg.eigh(H)
            P = np.abs(v) ** 2
            Wk = P.T @ G
            wn = w
        no = int(np.searchsorted(wn, e_f))                  # states below the global Fermi level at this k
        occE.append(wn[:no]); occW.append(Wk[:no]); empE.append(wn[no:]); empW.append(Wk[no:])
        rel = Wk / share[None, :]
        for j in range(len(names)):
            mine = rel[:, j] >= thr
            own[j].append(wn[mine])
            o = mine[:no]
            if o.any():
                vbm[j] = max(vbm[j], wn[:no][o].max())
            e = mine[no:]
            if e.any():
                cbm[j] = min(cbm[j], wn[no:][e].min())
        if want_eps:
            dHs = []
            for a in (0, 1):
                m = sp.coo_matrix((1j * dvec[:, a] * ph, (hr.rows, hr.cols)), shape=(nw, nw)).toarray()
                dHs.append(torch.from_numpy(m + m.conj().T).to(dev) if torch is not None else m + m.conj().T)
            cache = {}
            for j in want_eps:
                e_j = (eps_split or {}).get(names[j], (split or {}).get(names[j]))
                nj = no if e_j is None else int(np.searchsorted(wn, float(e_j)))
                if nj not in cache:
                    cache[nj] = _kubo_sv(w, v, nj, dHs, Mt if torch is not None else metal_orb, de_min, torch)
                chi[j] += float((Wk[:nj, j] * cache[nj]).sum())
    nk = len(kpts)
    oE = np.concatenate(occE); oW = np.concatenate(occW) / nk
    eE = np.concatenate(empE); eW = np.concatenate(empW) / nk
    oi = np.argsort(oE)[::-1]; ei = np.argsort(eE)
    oE, oW, eE, eW = oE[oi], oW[oi], eE[ei], eW[ei]

    def mean_first(Es, Ws, n):
        c = np.cumsum(Ws); c0 = np.concatenate([[0.0], c[:-1]])
        ov = np.clip(np.minimum(c, n) - c0, 0, None)
        return float(np.sum(ov * Es) / max(ov.sum(), 1e-12))
    if split:
        aE = np.concatenate([oE, eE]); aW = np.concatenate([oW, eW])
    out = {}
    for j, nm in enumerate(names):
        na = len(groups[nm])
        E_j = np.sort(np.concatenate(own[j]))
        if split and nm in split:
            s_ = float(split[nm])
            lo, hi = aE < s_, aE >= s_
            io = np.argsort(aE[lo])[::-1]; ie = np.argsort(aE[hi])
            e_v = mean_first(aE[lo][io], aW[lo][io, j], nv_per_atom * na)
            e_c = mean_first(aE[hi][ie], aW[hi][ie, j], nc_per_atom * na)
            below, above = E_j[E_j < s_], E_j[E_j >= s_]
            v_ = float(below.max()) if len(below) else -np.inf
            c_ = float(above.min()) if len(above) else np.inf
            e_bp, how = 0.5 * (e_v + e_c), "own_split"
        else:
            e_v = mean_first(oE, oW[:, j], nv_per_atom * na)
            e_c = mean_first(eE, eW[:, j], nc_per_atom * na)
            e_bp = 0.5 * (e_v + e_c)
            v_, c_, how = float(vbm[j]), float(cbm[j]), "fermi_split"
            # the states either side of E_F bound the group's gap only when E_F lies in it; the branch point always
            # does (it averages the group's valence and conduction states), so a split that misses it cut a band
            if len(E_j) > 1 and not (np.isfinite(v_) and np.isfinite(c_) and v_ < e_bp < c_):
                v_, c_ = _gap_near(E_j, e_bp, edge_window)
                how = "gap_search"
        rec = dict(vbm=v_, cbm=c_, edges=how, e_v=e_v, e_c=e_c, e_bp=e_bp, n_atoms=int(na))
        if j in want_eps:
            vol = volumes[nm]
            eps = 1.0 + 4 * np.pi * E2 * chi[j] / (vol * nk)
            nsp = float(sum(NSP.get(s, 4) for s in symbols[np.asarray(groups[nm])]))
            eps_penn = 1.0 + (37.13 * np.sqrt(nsp / vol) / max(e_c - e_v, 0.5)) ** 2
            rec.update(eps_kubo=float(eps), eps_penn=float(eps_penn))
        out[nm] = rec
    return out


def _layer_volume(atoms, members, all_heavy):
    """volume of a group: its atoms x the volume per atom of the atoms around it. In a layered cell (vacuum or not) the
    thickness of the group along the stacking axis x the in-plane area; otherwise the mean atomic volume of the cell."""
    L = atoms.cell.lengths()
    frac = atoms.get_scaled_positions(wrap=True)
    for ax in (2, 0, 1):
        s = np.sort(frac[members, ax])
        if len(s) < 3:
            continue
        gaps = np.diff(np.concatenate([s, [s[0] + 1.0]]))
        thick = (1.0 - gaps.max()) * L[ax]
        other = np.setdiff1d(all_heavy, members)
        if len(other) and thick < 0.8 * L[ax]:
            area = np.linalg.norm(np.cross(*[atoms.cell[i] for i in range(3) if i != ax]))
            spacing = np.median(np.diff(s)[np.diff(s) > 0.3 / L[ax]]) * L[ax] if np.any(np.diff(s) > 0.3 / L[ax]) else 1.5
            return area * (thick + spacing)
    nonvac = atoms.get_volume()
    return nonvac * len(members) / max(1, len(all_heavy))


def _stoich_pick(cands, key, sym, comp, n):
    """``n`` atoms from ``cands`` in the stoichiometry ``comp`` (species -> fraction), smallest ``key`` first per
    species. The branch-point windows count states per atom, so a group only gives a meaningful E_BP when its
    composition is that of the material (an O-rich slice of an oxide reads eV high, a cation-rich one eV low)."""
    out = []
    for s, f in comp.items():
        c = cands[sym[cands] == s]
        if len(c):
            out.extend(c[np.argsort(key[c], kind="stable")][:max(1, int(round(f * n)))])
    return np.array(sorted(out), int)


def neutrality_steps(lu, kpts, device="numpy", pinning="dielectric", zone_depth=None, eps=None, eps_bounds=(2.0, 14.0),
                     n_occ=None, hr_interior=None, central=2.5, stoich=True, minor_frac=0.1, reread=None, raw=None,
                     eps_split="global", edge_thr=1.0):
    """Screened neutrality steps for every interface of a ZeroFieldLineup (after domains, depths and interfaces are
    known). The interface-zone levels come from the RAW model (its own energy zero where it sees both sides), the
    interior levels and dielectric constants from the raw model too, split into occupied and empty states at the raw
    model's Fermi level.
    ``hr_interior`` (a shifted copy of the model, e.g. the current alignment) re-reads the interiors of the domains in
    ``reread`` (indices; None = all) on that model, split at its own Fermi level; the other domains keep their raw
    readout. Only a layer without an interior needs this: a thick layer's readout is a property of the layer, and on
    an aligned model whose Fermi level crosses its bands (a degenerate semiconductor) the split would corrupt it.
    ``raw``: the ``raw`` entry of an earlier result for the same lineup, to reuse its raw-model readouts.
    Returns dict(steps={k: VB_b - VB_a}, domains={label: {...}}, interfaces=[...], zones=..., raw=...).
    ``pinning``: "dielectric" (Moench S from in-situ eps, harmonic mean), a number (fixed S), or 0 (pure neutrality).
    ``eps_split``: where each interior's Kubo sum splits occupied from empty states. "global" (default): the model's
    Fermi level, the convention the benchmarks were validated with; other layers' states inside a layer's gap then
    count as final states. "own_gap": the layer's own midgap (experimental).
    ``edge_thr``: weight (in units of an even share) a state needs on a layer's interior to count as that layer's
    band edge."""
    at = lu.atoms
    sym = np.array(at.get_chemical_symbols())
    heavy = sym != "H"
    J = lu.opts["joint_depth"] if zone_depth is None else zone_depth
    depth, iface = lu.depth, lu.iface_of
    inner_groups, zone_groups, metals, comps = {}, {}, [], {}
    dkey = np.where(np.isfinite(depth), depth, 1e9)
    # distance to the nearest passivating H: a film's H-terminated face is a boundary like an interface, and the
    # layer's interior (its bulk-like reference) must be taken away from both
    Hs = np.where(~heavy)[0]
    if len(Hs):
        dH = np.array([at.get_distances(int(a), Hs, mic=True).min() if heavy[a] else 0.0 for a in range(len(at))])
    else:
        dH = np.full(len(at), 1e9)
    bkey = np.minimum(dkey, dH)                              # distance to the nearest interface or passivated face
    for d in lu.domains:
        m = d.atoms[heavy[d.atoms]]
        if d.kind == "metal":
            metals += list(d.atoms)
        sp_, cnt = np.unique(sym[m], return_counts=True)
        # species below minor_frac of a layer are foreign fragments merged into it (an interface O bonded to substrate
        # Si), not part of its stoichiometry: they would otherwise be pulled into the interior from the interface
        major = {s_: c for s_, c in zip(sp_, cnt / cnt.sum()) if c >= minor_frac} or dict(zip(sp_, cnt / cnt.sum()))
        tot = sum(major.values())
        comps[d.index] = {s_: c / tot for s_, c in major.items()}
        mm = m[np.isin(sym[m], list(comps[d.index]))]
        b = bkey[mm]
        bmax = b.max() if len(b) else np.inf
        # the central slab (farthest from every interface and passivated face): the model's drift is smallest there
        inner = mm[b >= max(J, bmax - central)]
        if len(inner) < 6:
            inner = mm[b >= J]
        inner = inner if len(inner) >= 6 else mm
        if stoich and len(comps[d.index]) > 1:
            pool = mm[b >= J] if np.sum(b >= J) >= 6 else mm
            inner = _stoich_pick(pool, -bkey, sym, comps[d.index], max(len(inner), 6))
        inner_groups[f"int:{d.index}"] = inner
    for k, f in enumerate(lu.interfaces):
        for side in (f.a, f.b):
            dm = lu.domains[side].atoms
            cand = dm[heavy[dm] & (iface[dm] == k) & np.isin(sym[dm], list(comps[side]))]
            z = cand[depth[cand] < J]
            if len(z) == 0:
                z = np.intersect1d(np.asarray(f.atoms, int), dm)
            if stoich and len(z) and len(comps[side]) > 1 and len(cand):
                # keep the zone local: a species missing within the zone is completed only from just behind it
                pool = cand[depth[cand] < J + 2.0]
                z = _stoich_pick(pool if len(pool) else cand, dkey, sym, comps[side], max(len(z), 6))
            if len(z):
                zone_groups[f"zone:{k}:{side}"] = z
    gapped = [d for d in lu.domains if d.kind == "gapped"]
    all_heavy = np.where(heavy)[0]
    vols = {f"int:{d.index}": _layer_volume(at, inner_groups[f"int:{d.index}"], all_heavy) for d in gapped}
    use_eps = pinning == "dielectric" and eps is None
    nocc = int(round(sum(ZVAL[s] for s in sym))) if n_occ is None else int(n_occ)
    eps_groups = [f"int:{d.index}" for d in gapped] if use_eps else []
    sel = inner_groups if hr_interior is None or reread is None else \
        {g: v for g, v in inner_groups.items() if int(g.split(":")[1]) in {int(i) for i in reread}}
    def read_interiors(h, grp, e_f):
        if eps_split not in ("global", "own_gap"):
            raise ValueError(f"eps_split must be 'global' or 'own_gap', not {eps_split!r}")
        eg = [g for g in eps_groups if g in grp]
        kw = dict(device=device, volumes=vols, metal_atoms=metals, n_occ=nocc, thr=edge_thr)
        if not eg or eps_split == "global":
            return group_levels(h, lu.atom_of_orb, sym, grp, kpts, eps_groups=eg, e_f=e_f, **kw)
        first = group_levels(h, lu.atom_of_orb, sym, grp, kpts, e_f=e_f, **kw)
        mids = {g: 0.5 * (r["vbm"] + r["cbm"]) for g, r in first.items()
                if np.isfinite(r["vbm"]) and np.isfinite(r["cbm"])}
        return group_levels(h, lu.atom_of_orb, sym, grp, kpts, eps_groups=eg, e_f=e_f, eps_split=mids, **kw)

    if raw is None:
        e_f = fermi_level(lu.hr, kpts, nocc, device)
        need = inner_groups if hr_interior is None or reread is not None else {}
        raw = dict(e_f=e_f, zones=group_levels(lu.hr, lu.atom_of_orb, sym, zone_groups, kpts, device=device, n_occ=nocc,
                                               e_f=e_f, thr=edge_thr),
                   inner=read_interiors(lu.hr, need, e_f) if need else {})
    inner = dict(raw["inner"])
    if hr_interior is not None and sel:
        inner.update(read_interiors(hr_interior, sel, fermi_level(hr_interior, kpts, nocc, device)))
    zones = raw["zones"]
    dom = {}
    for d in lu.domains:
        r = dict(inner.get(f"int:{d.index}", {}))
        if d.kind == "gapped":
            if eps is not None:
                e = float(eps.get(d.label, eps.get(d.index, 4.0)))
            elif "eps_kubo" in r:
                e = r["eps_kubo"] if r["eps_kubo"] >= eps_bounds[0] else r["eps_penn"]
            else:
                e = np.nan
            r["eps"] = float(np.clip(e, *eps_bounds)) if np.isfinite(e) else np.nan
        dom[d.index] = r
    steps, recs = {}, []
    for k, f in enumerate(lu.interfaces):
        A, B = lu.domains[f.a], lu.domains[f.b]
        za, zb = zones.get(f"zone:{k}:{f.a}"), zones.get(f"zone:{k}:{f.b}")
        if za is None or zb is None or (A.kind == "metal" and B.kind == "metal"):
            continue
        D = zb["e_bp"] - za["e_bp"]
        if A.kind == "metal" or B.kind == "metal":
            ins = B if A.kind == "metal" else A
            relI = dom[ins.index]["vbm"] - dom[ins.index]["e_bp"]
            N = relI if ins is B else -relI                      # VB_ins - E_F with E_F at the insulator's CNL
            s = moench_S(dom[ins.index]["eps"]) if pinning == "dielectric" else float(pinning)
        else:
            N = (dom[B.index]["vbm"] - dom[B.index]["e_bp"]) - (dom[A.index]["vbm"] - dom[A.index]["e_bp"])
            if pinning == "dielectric":
                ea, eb = dom[A.index]["eps"], dom[B.index]["eps"]
                s = moench_S(2.0 / (1.0 / ea + 1.0 / eb))
            else:
                s = float(pinning)
        steps[k] = N + s * D
        recs.append(dict(interface=k, domains=[A.label, B.label], N=float(N), D=float(D), S=float(s), step=float(N + s * D)))
    return dict(steps=steps, domains={lu.domains[i].label: v for i, v in dom.items()}, interfaces=recs, zones=zones,
                raw=raw)
