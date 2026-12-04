#!/usr/bin/env python3
"""
Check the mass source: the tracer mass in the domain, sum of rhoadv_0 * dV, against
the mass the rate table says was released by the plotfile's time.

    check_tracer_mass.py PLOTFILE [--geom PLOTFILE_WITH_detJ] [--rate release_rate.txt]

dV = dx * dy * dz * detJ, with dz the computational (uniform) spacing of the plotfile
header.  detJ is read from PLOTFILE, or from --geom when PLOTFILE does not hold it
(the terrain is static, so any plotfile of the same mesh will do).  The two agree only
while no tracer has left the domain.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Tools"))
from erf_plotfile import read_fields  # noqa: E402


def released(rate_file, t):
    d = np.loadtxt(rate_file, comments="#")
    tt, m = d[:, 0], d[:, 1]
    if t <= tt[0]:
        return 0.0
    te = min(t, tt[-1])
    keep = tt < te
    ts = np.append(tt[keep], te)
    ms = np.append(m[keep], np.interp(te, tt, m))
    return float(np.sum(0.5 * (ms[1:] + ms[:-1]) * np.diff(ts)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plotfile")
    ap.add_argument("--geom", help="plotfile holding detJ, if PLOTFILE does not")
    ap.add_argument("--rate", default=os.path.join(HERE, "release_rate.txt"))
    a = ap.parse_args()

    hdr, d = read_fields(a.plotfile, ["rhoadv_0"])
    rs = np.array(d["rhoadv_0"])
    try:
        _, g = read_fields(a.plotfile, ["detJ"])
    except KeyError:
        if not a.geom:
            raise SystemExit("no detJ in %s; pass --geom" % a.plotfile)
        _, g = read_fields(a.geom, ["detJ"])
    J = np.array(g["detJ"])

    dx, dy, dz = hdr["dx"][0][:3] if isinstance(hdr["dx"][0], list) else hdr["dx"][:3]
    m_tracer = float(np.sum(rs * J)) * dx * dy * dz
    m_rel = released(a.rate, hdr["time"])
    print("t = %.3f s: tracer mass %.6e kg, released %.6e kg, ratio %.6f, min rhoadv_0 %.3e"
          % (hdr["time"], m_tracer, m_rel, m_tracer / m_rel if m_rel else float("nan"), rs.min()))


if __name__ == "__main__":
    main()
