#!/usr/bin/env python3
"""
Write input_sounding for the Satartia case: a neutral log-law wind at constant theta,
the same profile that inflow_log_law.* imposes on the inflow faces, so the interior
starts consistent with the inflow (with erf.input_sounding_wind_above_ground = true
the heights below are read as heights above the local ground).

The defaults MUST match inflow_log_law.speed/height/direction and erf.most.z0 in
inputs_satartia; change both together.

input_sounding format: "p_surf[mb] theta_surf[K] qv_surf[g/kg]", then rows of
"z[m] theta[K] qv[g/kg] u[m/s] v[m/s]".

Usage:
    make_sounding.py [--speed 5] [--height 10] [--direction 270] [--z0 0.1] [--theta 300]
"""
import argparse

import numpy as np

KAPPA = 0.41


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=5.0, help="wind speed at --height [m/s]")
    ap.add_argument("--height", type=float, default=10.0, help="reference height [m]")
    ap.add_argument("--direction", type=float, default=270.0,
                    help="direction the wind blows FROM [deg, meteorological]")
    ap.add_argument("--z0", type=float, default=0.1, help="roughness length [m]")
    ap.add_argument("--theta", type=float, default=300.0, help="potential temperature [K]")
    ap.add_argument("--psurf", type=float, default=1013.0, help="surface pressure [mb]")
    ap.add_argument("--ztop", type=float, default=3000.0, help="top of the sounding [m]")
    ap.add_argument("--out", default="input_sounding")
    a = ap.parse_args()

    ustar = KAPPA * a.speed / np.log((a.height + a.z0) / a.z0)
    # unit vector the wind blows TOWARDS
    th = np.radians(a.direction)
    ex, ey = -np.sin(th), -np.cos(th)

    z = np.concatenate([[0.0], np.geomspace(1.0, a.ztop, 60)])
    U = ustar / KAPPA * np.log((z + a.z0) / a.z0)

    with open(a.out, "w") as f:
        f.write("%.2f %.2f 0.0\n" % (a.psurf, a.theta))
        for zi, Ui in zip(z, U):
            f.write("%10.3f %.2f 0.0 %10.5f %10.5f\n" % (zi, a.theta, Ui * ex, Ui * ey))
    print("wrote %s: %.1f m/s at %.0f m from %.0f deg, u* = %.3f m/s, z0 = %g m"
          % (a.out, a.speed, a.height, a.direction, ustar, a.z0))


if __name__ == "__main__":
    main()
