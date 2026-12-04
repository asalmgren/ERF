#!/usr/bin/env python3
"""
Nominal (terrain-free) z levels for erf.terrain_z_levels: dz0 at the ground, growing by
`ratio` per cell up to dzmax, then uniform dzmax to at least ztop.  Prints the three
inputs lines that must agree (z levels, number of cells, domain top).

Usage:
    make_zlevels.py [--dz0 1.5] [--ratio 1.1] [--dzmax 20] [--ztop 750]
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dz0", type=float, default=1.5)
    ap.add_argument("--ratio", type=float, default=1.1)
    ap.add_argument("--dzmax", type=float, default=20.0)
    ap.add_argument("--ztop", type=float, default=750.0)
    a = ap.parse_args()

    z, dz = [0.0], a.dz0
    while z[-1] < a.ztop:
        z.append(z[-1] + dz)
        dz = min(dz * a.ratio, a.dzmax)
    nz = len(z) - 1
    print("# %d cells: dz %.2f m at the ground, %.0f m above %.0f m, top at %.2f m"
          % (nz, a.dz0, a.dzmax, next(zz for zz, z1 in zip(z, z[1:]) if z1 - zz >= a.dzmax - 1e-9), z[-1]))
    print("erf.terrain_z_levels = " + " ".join("%.4f" % v for v in z))
    print("amr.n_cell (z)       = %d" % nz)
    print("geometry.prob_hi (z) = %.4f" % z[-1])


if __name__ == "__main__":
    main()
