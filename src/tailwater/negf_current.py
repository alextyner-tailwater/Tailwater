"""Current-density visualisations for the NEGF device, the way kwant draws them.

Builds a kwant scattering system (one scalar site per Wannier orbital, placed at the orbital's position) from
the device's principal-layer blocks H00 (intra-layer) and H01 (layer -> layer+1) at the transverse Gamma point,
attaches the two semi-infinite leads, computes the scattering wavefunctions at an energy with kwant, and renders:
  - "current": streamlines of the local current density (kwant.plotter.current), and
  - "density": the local density of the scattering states (kwant.plotter.density).

The orbital positions are projected onto the transport axis and the transverse direction with the largest spread,
so the plot is the current flowing through the device from left to right.
"""
import numpy as np


def _project(pos3d, transport):
    """2D coordinates: x = along transport, y = the transverse axis with the largest spread."""
    t = np.asarray(transport, float)
    t = t / np.linalg.norm(t)
    perp = pos3d - np.outer(pos3d @ t, t)
    # principal transverse axis = direction of largest variance in the plane perpendicular to transport
    if np.allclose(perp, 0):
        u = np.array([1.0, 0.0, 0.0])
    else:
        _, _, vh = np.linalg.svd(perp - perp.mean(0), full_matrices=False)
        u = vh[0]
    x = pos3d @ t
    y = pos3d @ u
    return np.stack([x - x.min(), y - y.min()], axis=1)


def build_system(H00, H01, pos2d, period, nd, u_dev=None, thresh=1e-10):
    """kwant scattering system: nd principal layers along +x, a lead on each end. u_dev: (nd, nw) onsite shifts."""
    import kwant
    H00 = np.asarray(H00); H01 = np.asarray(H01)
    nw = H00.shape[0]
    lat = kwant.lattice.general([[float(period), 0.0]], [tuple(p) for p in pos2d], norbs=1)
    sub = lat.sublattices
    iu, ju = np.triu_indices(nw, 1)
    off = [(i, j) for i, j in zip(iu, ju) if abs(H00[i, j]) > thresh]      # intra-layer, upper triangle
    hop = [(i, j) for i in range(nw) for j in range(nw) if abs(H01[j, i]) > thresh]  # layer n -> n+1

    syst = kwant.Builder()
    for n in range(nd):                                   # all onsites first, so inter-layer hoppings find both ends
        du = u_dev[n] if u_dev is not None else np.zeros(nw)
        for i in range(nw):
            syst[sub[i](n)] = H00[i, i].real + float(np.real(du[i]))
    for n in range(nd):
        for i, j in off:
            syst[sub[i](n), sub[j](n)] = H00[i, j]
        if n + 1 < nd:
            for i, j in hop:
                syst[sub[i](n + 1), sub[j](n)] = H01[j, i]

    def make_lead(du):
        lead = kwant.Builder(kwant.TranslationalSymmetry([-float(period), 0.0]))
        for i in range(nw):
            lead[sub[i](0)] = H00[i, i].real + float(du[i])
        for i, j in off:
            lead[sub[i](0), sub[j](0)] = H00[i, j]
        for i, j in hop:
            lead[sub[i](1), sub[j](0)] = H01[j, i]
        return lead

    left = u_dev[0] if u_dev is not None else np.zeros(nw)
    right = u_dev[-1] if u_dev is not None else np.zeros(nw)
    syst.attach_lead(make_lead(np.real(left)))
    syst.attach_lead(make_lead(np.real(right)).reversed())
    return syst.finalized()


def plot(fsyst, energy, out_png, kind="current", from_lead=0, title="", density=1.6, linewidth=0.7, dpi=130):
    """Render current streamlines (kind='current') or state density (kind='density') at `energy` to out_png.

    Current is drawn as thin streamlines (matplotlib streamplot) over a current-magnitude heatmap, so the lines
    stay thin regardless of the current scale (the kwant 'current tube' renderer makes them thick)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import kwant

    wf = kwant.wave_function(fsyst, float(energy))
    leads = [from_lead] if from_lead in (0, 1) else [0, 1]
    psis = np.vstack([wf(L) for L in leads]) if any(wf(L).shape[0] for L in leads) else np.zeros((0, len(fsyst.sites)))
    nmodes = int(psis.shape[0])
    xs = np.array([s.pos[0] for s in fsyst.sites]); ys = np.array([s.pos[1] for s in fsyst.sites])
    aspect = (xs.max() - xs.min()) / max(1e-9, (ys.max() - ys.min()))
    fig, ax = plt.subplots(figsize=(min(14.0, 3.5 + 1.1 * aspect), 3.2))
    peak = 0.0
    if nmodes == 0:
        ax.text(0.5, 0.5, f"No propagating modes at E = {energy:.3f} eV", ha="center", va="center", transform=ax.transAxes)
    elif kind == "density":
        rho = sum(np.abs(psis[m]) ** 2 for m in range(nmodes))
        kwant.plotter.density(fsyst, rho, ax=ax, cmap="inferno")
        peak = float(rho.max())
    else:
        J = kwant.operator.Current(fsyst)
        cur = sum(J(psis[m]) for m in range(nmodes))
        peak = float(np.abs(cur).max())
        field, box = kwant.plotter.interpolate_current(fsyst, cur, n=12)
        (x0, x1), (y0, y1) = box
        nx, ny = field.shape[:2]
        X = np.linspace(x0, x1, nx); Y = np.linspace(y0, y1, ny)
        Jx, Jy = field[:, :, 0].T, field[:, :, 1].T
        speed = np.hypot(Jx, Jy)
        ax.imshow(speed, extent=[x0, x1, y0, y1], origin="lower", cmap="inferno", aspect="auto", alpha=0.9)
        ax.streamplot(X, Y, Jx, Jy, color="white", density=float(density), linewidth=float(linewidth),
                      arrowsize=0.8, arrowstyle="->")
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_title(title or f"{'State density' if kind == 'density' else 'Current density'} at E = {energy:.3f} eV "
                 f"({nmodes} modes)")
    ax.set_xlabel("transport (Å)"); ax.set_ylabel("transverse (Å)")
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return dict(modes=nmodes, peak=peak, sites=len(fsyst.sites))
