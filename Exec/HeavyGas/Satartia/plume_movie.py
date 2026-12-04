#!/usr/bin/env python3
"""
Movie of the Satartia CO2 plume from ERF plotfiles: a map of the CO2 mass fraction at the
ground over the terrain, above a vertical section through the release point along the wind,
drawn in true elevation.  numpy + matplotlib only.

    python3 plume_movie.py [plt_*] [--dir 270] [--out frames] [--mp4 plume.mp4] [--np 8]

With no plotfiles it takes every plt_[0-9]* in the current directory.  The wind direction
(meteorological, the direction it blows FROM) is taken from a U*_D<dir>* directory name when
--dir is not given.  The map is zoomed to the plume of the last plotfile.
On Perlmutter: module load python; ffmpeg is needed only for --mp4.
"""
import argparse
import glob
import math
import os
import re
import shutil
import subprocess
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.colors import LogNorm, LightSource    # noqa: E402

FIELD = "heavy_gas_mass_fraction"
QMIN, QMAX = 1e-3, 1.0      # colour range of the mass fraction; below QMIN is not drawn
SEC_TOP = 120.0             # the section shows up to this height above the highest ground on it [m]


# ---------------------------------------------------------------- plotfile reading
def read_header(pf):
    with open(os.path.join(pf, "Header")) as fh:
        lines = [ln.rstrip("\n") for ln in fh]
    ncomp = int(lines[1])
    names = lines[2:2 + ncomp]
    i = 2 + ncomp
    time = float(lines[i + 1])
    lo = [float(v) for v in lines[i + 3].split()]
    hi = [float(v) for v in lines[i + 4].split()]
    corners = re.findall(r"\(([-\d,]+)\)", lines[i + 6])
    n = [int(b) - int(a) + 1 for a, b in zip(corners[0].split(","), corners[1].split(","))]
    return dict(names=names, time=time, lo=lo, hi=hi, n=n)


def read_fields(pf, fields):
    """Level-0 cell data, data[f][i, j, k], of a single-level plotfile."""
    hdr = read_header(pf)
    out = {f: np.zeros(hdr["n"]) for f in fields}
    comps = [hdr["names"].index(f) for f in fields]
    ld = os.path.join(pf, "Level_0")
    with open(os.path.join(ld, "Cell_H")) as fh:
        cell_h = fh.read()
    ncomp = int(cell_h.split("\n")[2])
    for fname, off in re.findall(r"FabOnDisk:\s+(\S+)\s+(\d+)", cell_h):
        with open(os.path.join(ld, fname), "rb") as fh:
            fh.seek(int(off))
            h = fh.readline().decode()
            m = re.search(r"\((\d+), \(([\d ]+)\)\)\)\(", h)   # the byte-order descriptor
            nbytes, order = int(m.group(1)), m.group(2).split()
            dt = np.dtype("f8" if nbytes == 8 else "f4").newbyteorder("<" if order[0] == str(nbytes) else ">")
            flo, fhi = [[int(v) for v in c.split(",")] for c in re.findall(r"\(([-\d,]+)\)", h.split(")))")[1])[:2]]
            sh = [fhi[d] - flo[d] + 1 for d in range(3)]
            a = np.fromfile(fh, dtype=dt, count=ncomp * sh[0] * sh[1] * sh[2]).reshape(ncomp, sh[2], sh[1], sh[0])
        for f, c in zip(fields, comps):
            out[f][flo[0]:fhi[0] + 1, flo[1]:fhi[1] + 1, flo[2]:fhi[2] + 1] = a[c].transpose(2, 1, 0)
    return hdr, out


def ground_and_faces(zc):
    """Heights of the cell faces in each column from the cell-centre z_phys: the first cell is
    ~1/1.1 of the second, so the ground is half a first cell below the first centre."""
    zf = np.empty(zc.shape[:-1] + (zc.shape[-1] + 1,))
    zf[..., 1:-1] = 0.5 * (zc[..., 1:] + zc[..., :-1])
    zf[..., 0] = zc[..., 0] - (zc[..., 1] - zc[..., 0]) / 2.1
    zf[..., -1] = zc[..., -1] + (zc[..., -1] - zc[..., -2]) / 2
    return zf


# ---------------------------------------------------------------- layout
def plume_extent(pf, dx, lo, margin=600.0, minsize=3000.0):
    """Square map window around the ground-level plume of plotfile pf and the release point."""
    _, d = read_fields(pf, [FIELD])
    m = d[FIELD][:, :, 0] > QMIN
    xs = lo[0] + dx[0] * (np.arange(m.shape[0]) + 0.5)
    ys = lo[1] + dx[1] * (np.arange(m.shape[1]) + 0.5)
    x0, x1, y0, y1 = 0.0, 0.0, 0.0, 0.0
    if m.any():
        ii, jj = np.nonzero(m)
        x0, x1 = min(0.0, xs[ii].min()), max(0.0, xs[ii].max())
        y0, y1 = min(0.0, ys[jj].min()), max(0.0, ys[jj].max())
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    half = max(x1 - x0, y1 - y0, minsize - 2 * margin) / 2 + margin
    return [cx - half, cx + half, cy - half, cy + half]


def section_cells(direction, lo, hi, dx, n):
    """Cells along the line through the release point (0, 0) in the downwind direction:
    (i, j) indices and the downwind distance of each sample."""
    th = math.radians(direction)
    ux, uy = -math.sin(th), -math.cos(th)     # wind from `direction` blows toward (ux, uy)
    step = min(dx[0], dx[1])
    smax = math.hypot(hi[0] - lo[0], hi[1] - lo[1])
    s = np.arange(-smax, smax, step)
    x, y = s * ux, s * uy
    ok = (x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])
    s, x, y = s[ok], x[ok], y[ok]
    i = np.clip(((x - lo[0]) / dx[0]).astype(int), 0, n[0] - 1)
    j = np.clip(((y - lo[1]) / dx[1]).astype(int), 0, n[1] - 1)
    return i, j, s, (ux, uy)


# ---------------------------------------------------------------- one frame
def frame(job):
    pf, png, cfg = job
    hdr, d = read_fields(pf, [FIELD, "z_phys", "rhoadv_0", "detJ"])
    lo, hi, n, dx = cfg["lo"], cfg["hi"], hdr["n"], cfg["dx"]
    q, zc = d[FIELD], d["z_phys"]
    zf = ground_and_faces(zc)
    ground = zf[:, :, 0]
    mass = (d["rhoadv_0"] * d["detJ"]).sum() * dx[0] * dx[1] * dx[2]

    fig = plt.figure(figsize=(9, 10.5), dpi=120)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.6, 1.0], hspace=0.2,
                          left=0.1, right=0.97, top=0.96, bottom=0.06)
    norm = LogNorm(QMIN, QMAX)
    cmap = plt.get_cmap("inferno_r").copy()

    # ---- map: hillshaded terrain, elevation contours, CO2 at the ground
    ax = fig.add_subplot(gs[0])
    ext = [lo[0], hi[0], lo[1], hi[1]]
    shade = LightSource(azdeg=315, altdeg=35).hillshade(ground.T, vert_exag=4, dx=dx[0], dy=dx[1])
    ax.imshow(shade, origin="lower", extent=ext, cmap="gray", vmin=-0.3, vmax=1.3)
    xs = lo[0] + dx[0] * (np.arange(n[0]) + 0.5)
    ys = lo[1] + dx[1] * (np.arange(n[1]) + 0.5)
    cs = ax.contour(xs, ys, ground.T, levels=np.arange(20, 130, 10), colors="k", linewidths=0.4, alpha=0.5)
    ax.clabel(cs, fmt="%d m", fontsize=6)
    qg = np.ma.masked_less(q[:, :, 0].T, QMIN)
    im = ax.imshow(qg, origin="lower", extent=ext, cmap=cmap, norm=norm, alpha=0.85, interpolation="nearest")
    ax.plot(cfg["sx"], cfg["sy"], "--", color="deepskyblue", lw=1)
    ax.plot(0, 0, marker="*", ms=14, color="cyan", mec="k")
    e = cfg["extent"]
    ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3]); ax.set_aspect("equal")
    ux, uy = cfg["wind"]
    L = 0.08 * (e[1] - e[0])
    ax.annotate("", xy=(e[0] + 0.1 * (e[1] - e[0]) + ux * L, e[3] - 0.1 * (e[3] - e[2]) + uy * L),
                xytext=(e[0] + 0.1 * (e[1] - e[0]), e[3] - 0.1 * (e[3] - e[2])),
                arrowprops=dict(arrowstyle="-|>", color="w", lw=2))
    ax.text(e[0] + 0.1 * (e[1] - e[0]), e[3] - 0.1 * (e[3] - e[2]) - 0.06 * (e[3] - e[2]), "wind",
            color="w", ha="center", fontsize=9, weight="bold")
    ax.set_xlabel("x (east) [m]"); ax.set_ylabel("y (north) [m]")
    ax.set_title("CO$_2$ mass fraction at the ground    t = %4.0f s    CO$_2$ in domain %.2f kt"
                 % (hdr["time"], mass / 1e6), fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02, label="CO$_2$ mass fraction")

    # ---- vertical section along the wind, in true elevation
    ax2 = fig.add_subplot(gs[1])
    i, j, s = cfg["si"], cfg["sj"], cfg["ss"]
    zsec = zf[i, j, :]                                     # (ns, nz+1) face heights
    ssec = np.concatenate([s - 0.5 * cfg["ds"], [s[-1] + 0.5 * cfg["ds"]]])
    S = np.repeat(ssec[:, None], zsec.shape[1], axis=1)
    Z = 0.5 * (np.vstack([zsec[:1], zsec]) + np.vstack([zsec, zsec[-1:]]))  # faces between samples
    qs = np.ma.masked_less(q[i, j, :], QMIN)
    ax2.pcolormesh(S, Z, qs, cmap=cmap, norm=norm, shading="flat")
    gsec = zsec[:, 0]
    ax2.fill_between(s, 0, gsec, color="#8a7356", zorder=3)
    ax2.plot(s, gsec, color="k", lw=0.8, zorder=4)
    ax2.axvline(0, color="cyan", lw=0.8, ls=":", zorder=5)
    ax2.set_xlim(cfg["sec_s"]); ax2.set_ylim(cfg["sec_z"])
    ax2.set_facecolor("#dfe9f2")
    ax2.set_xlabel("distance downwind of the release [m]"); ax2.set_ylabel("elevation [m]")
    ax2.set_title("section along the wind through the release (dashed line)", fontsize=10)

    fig.savefig(png, dpi=120)
    plt.close(fig)
    return png


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plotfiles", nargs="*")
    p.add_argument("--dir", type=float, help="wind direction (from), deg; default from the directory name, else 270")
    p.add_argument("--out", default="frames")
    p.add_argument("--mp4", help="also write this movie with ffmpeg")
    p.add_argument("--fps", type=float, default=6)
    p.add_argument("--np", type=int, default=min(8, os.cpu_count() or 1))
    a = p.parse_args()

    pfs = a.plotfiles or glob.glob("plt_[0-9]*")
    pfs = sorted((f for f in pfs if os.path.isfile(os.path.join(f, "Header"))), key=lambda f: int(re.sub(r"\D", "", os.path.basename(f)) or 0))
    if not pfs:
        raise SystemExit("no plotfiles")
    if a.dir is None:
        m = re.search(r"_D(\d+)", os.getcwd())
        a.dir = float(m.group(1)) if m else 270.0

    hdr = read_header(pfs[-1])
    lo, hi, n = hdr["lo"], hdr["hi"], hdr["n"]
    dx = [(hi[d] - lo[d]) / n[d] for d in range(3)]
    extent = plume_extent(pfs[-1], dx, lo)
    i, j, s, wind = section_cells(a.dir, lo, hi, dx, n)
    # the section spans the map window, and its height the ground on it plus SEC_TOP
    _, z = read_fields(pfs[0], ["z_phys"])
    sx, sy = s * wind[0], s * wind[1]
    keep = (sx >= extent[0]) & (sx <= extent[1]) & (sy >= extent[2]) & (sy <= extent[3])
    i, j, s = i[keep], j[keep], s[keep]
    gsec = ground_and_faces(z["z_phys"][i, j, :])[:, 0]
    cfg = dict(lo=lo, hi=hi, dx=dx, extent=extent, wind=wind, si=i, sj=j, ss=s, ds=min(dx[0], dx[1]),
               sx=s * wind[0], sy=s * wind[1], sec_s=(s[0], s[-1]),
               sec_z=(gsec.min() - 5, gsec.max() + SEC_TOP))

    os.makedirs(a.out, exist_ok=True)
    jobs = [(pf, os.path.join(a.out, "plume.%04d.png" % k), cfg) for k, pf in enumerate(pfs)]
    with Pool(a.np) as pool:
        for png in pool.imap(frame, jobs):
            print(png, flush=True)

    if a.mp4:
        if not shutil.which("ffmpeg"):
            raise SystemExit("ffmpeg not found: make the movie elsewhere from %s/plume.%%04d.png" % a.out)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps),
                        "-i", os.path.join(a.out, "plume.%04d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", a.mp4], check=True)
        print(a.mp4)


if __name__ == "__main__":
    main()
