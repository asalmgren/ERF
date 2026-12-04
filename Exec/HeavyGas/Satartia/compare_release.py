#!/usr/bin/env python3
"""
Compare where the released gas goes in two or more Satartia runs (e.g. the dense-gas proxy,
inputs_satartia_dense197, against a control at the ambient theta).

For every plotfile time the runs share, prints for each run
  - tracer mass in the domain [kg] and its fraction of the mass released by then,
  - mass-weighted mean height of the gas above the local ground [m],
  - cloud depth: the highest cell centre above the ground with mass fraction s > --thresh [m],
  - footprint: area of the lowest layer with s > --thresh [km^2],
  - drift of the mass-weighted horizontal centroid from the rupture [m] and its bearing
    (direction it moved towards, degrees clockwise from north),
and writes compare_t<time>.png: the mass fraction in the lowest layer for each run, over the
terrain, with the rupture and the outline of Satartia (read off Fig. 5 of the CFD paper).

The mass fraction s is the plot variable scalar (rhoadv_0 / density, the passive tracer) or, in a
heavy-gas run (erf.heavy_gas), heavy_gas_mass_fraction, rho_g / (rho_d + rho_g). In both, rhoadv_0
is the mass of released gas per unit volume, so runs of the two kinds can be compared.

    compare_release.py scenarios/U1_D135_dense197 scenarios/U1_D135_control300 [--thresh 1e-3]
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Tools"))
from erf_plotfile import _read_cell_h, _read_fab, _read_header  # noqa: E402

# Satartia as outlined in Fig. 5 of the CFD paper, moved to the local frame (rupture at 0, 0);
FIG5_SOURCE = np.array([1441.0724703759938, 306.54474087364315])
TOWN = np.array([[672.76, 1520.75], [1063.70, 1699.19], [1012.87, 1770.34], [1070.17, 1863.27],
                 [1022.41, 1925.13], [1037.98, 2001.00], [745.20, 2325.72], [214.78, 1853.02]]) - FIG5_SOURCE


def read_level0(plotfile, fields):
    """Cell data of the named fields on level 0 as numpy arrays indexed [i, j, k]."""
    hdr = _read_header(plotfile)
    comps = [hdr["names"].index(f) for f in fields]
    lo, hi = hdr["domains"][0]
    shape = tuple(hi[d] - lo[d] + 1 for d in range(3))
    out = {f: np.zeros(shape) for f in fields}
    level_dir = os.path.join(plotfile, "Level_0")
    ncomp, _, boxes, fabs = _read_cell_h(level_dir)
    for (blo, bhi), (fname, off) in zip(boxes, fabs):
        flo, fhi, data = _read_fab(os.path.join(level_dir, fname), off, ncomp)
        n = [fhi[d] - flo[d] + 1 for d in range(3)]
        arr = np.frombuffer(data, dtype=np.float64 if data.itemsize == 8 else np.float32)
        arr = arr.reshape(ncomp, n[2], n[1], n[0])          # i fastest within a component
        sl = tuple(slice(blo[d] - flo[d], bhi[d] - flo[d] + 1) for d in range(3))
        for f, c in zip(fields, comps):
            out[f][blo[0]:bhi[0]+1, blo[1]:bhi[1]+1, blo[2]:bhi[2]+1] = \
                arr[c].transpose(2, 1, 0)[sl]
    return hdr, out


def fraction_name(plotfile):
    """The mass-fraction plot variable of this plotfile: scalar, or heavy_gas_mass_fraction."""
    names = _read_header(plotfile)["names"]
    for name in ("scalar", "heavy_gas_mass_fraction"):
        if name in names:
            return name
    raise SystemExit("%s has neither scalar nor heavy_gas_mass_fraction" % plotfile)


def released(t, rate_file=os.path.join(HERE, "release_rate.txt")):
    d = np.loadtxt(rate_file, comments="#")
    tt, m = d[:, 0], d[:, 1]
    keep = tt < t
    ts = np.append(tt[keep], t); ms = np.append(m[keep], np.interp(t, tt, m))
    return float(np.sum(0.5 * (ms[1:] + ms[:-1]) * np.diff(ts)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--thresh", type=float, default=1e-3)
    ap.add_argument("--extent", type=float, default=2500.0, help="half-width of the maps [m]")
    a = ap.parse_args()

    def steps(run):
        return {int(p.rsplit("_", 1)[1]): p for p in glob.glob(os.path.join(run, "plt_*"))
                if p.rsplit("_", 1)[1].isdigit()}
    common = sorted(set.intersection(*[set(steps(r)) for r in a.runs]))
    common = [s for s in common if s > 0]
    if not common:
        raise SystemExit("no plotfile step after 0 common to all runs")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("%-26s %6s %11s %7s %8s %8s %9s %8s %7s" % ("run", "t [s]", "tracer[kg]", "/rel",
          "zbar[m]", "depth[m]", "foot[km2]", "drift[m]", "bearing"))
    for step in common:
        fig, axes = plt.subplots(1, len(a.runs), figsize=(6 * len(a.runs), 5.6), squeeze=False)
        for ax, run in zip(axes[0], a.runs):
            pf = steps(run)[step]
            frac = fraction_name(pf)
            hdr, f = read_level0(pf, ["rhoadv_0", frac, "z_phys", "detJ"])
            f["s"] = f.pop(frac)
            dx, dy, dz = hdr["dx"][:3]
            x = hdr["prob_lo"][0] + (np.arange(f["s"].shape[0]) + 0.5) * dx
            y = hdr["prob_lo"][1] + (np.arange(f["s"].shape[1]) + 0.5) * dy
            ground = f["z_phys"][:, :, 0] - 0.5 * (f["z_phys"][:, :, 1] - f["z_phys"][:, :, 0])
            hag = f["z_phys"] - ground[:, :, None]          # height of the cell centres above ground
            m = f["rhoadv_0"] * f["detJ"] * dx * dy * dz     # tracer mass per cell
            M = m.sum()
            mp = np.clip(m, 0, None)
            zbar = (mp * hag).sum() / mp.sum()
            X, Y = np.meshgrid(x, y, indexing="ij")
            xc = (mp.sum(axis=2) * X).sum() / mp.sum()
            yc = (mp.sum(axis=2) * Y).sum() / mp.sum()
            cloud = f["s"] > a.thresh
            depth = hag[cloud].max() if cloud.any() else 0.0
            foot = cloud[:, :, 0].sum() * dx * dy / 1e6
            bearing = (np.degrees(np.arctan2(xc, yc)) + 360) % 360
            print("%-26s %6.0f %11.4e %7.4f %8.2f %8.1f %9.4f %8.1f %7.0f" % (
                os.path.basename(run.rstrip("/")), hdr["time"], M, M / released(hdr["time"]),
                zbar, depth, foot, np.hypot(xc, yc), bearing))

            ext = a.extent
            sel_x = np.abs(x) <= ext; sel_y = np.abs(y) <= ext
            s0 = np.clip(f["s"][:, :, 0], 1e-6, None)[np.ix_(sel_x, sel_y)]
            pc = ax.pcolormesh(x[sel_x], y[sel_y], np.log10(s0).T, vmin=-4, vmax=0,
                               cmap="viridis", shading="auto")
            ax.contour(x[sel_x], y[sel_y], ground[np.ix_(sel_x, sel_y)].T, levels=range(30, 120, 10),
                       colors="w", linewidths=0.5, alpha=0.6)
            town = np.vstack([TOWN, TOWN[:1]])
            ax.plot(town[:, 0], town[:, 1], "r-", lw=1.5, label="Satartia (Fig. 5)")
            ax.plot(0, 0, "r*", ms=12, label="rupture")
            ax.set_title("%s, t = %.0f s" % (os.path.basename(run.rstrip("/")), hdr["time"]))
            ax.set_aspect("equal"); ax.set_xlabel("x [m] (east)"); ax.set_ylabel("y [m] (north)")
            ax.legend(loc="lower right", fontsize=8)
            fig.colorbar(pc, ax=ax, label="log10 mass fraction, lowest layer")
        out = os.path.join(HERE, "compare_t%04d.png" % int(round(hdr["time"])))
        fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
        print("  wrote", out)


if __name__ == "__main__":
    main()
