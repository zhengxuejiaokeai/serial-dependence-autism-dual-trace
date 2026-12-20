# -*- coding: utf-8 -*-
"""
Fine bifurcation scan: locate the exact A_PV* where the memory bump (theta1)
and the stimulus bump (theta2) cross in height — the fold (saddle-node) point
at which serial dependence flips from repulsion to capture.

For each A_PV we run the Delta = 0.9 rad protocol and read off the two competing
E bumps from the averaged profile:
  h1 = max r_E within |theta| < 0.4            (memory bump at theta1 = 0)
  h2 = max r_E within |theta - 0.9| < 0.4      (stimulus bump at theta2 = 0.9)
The order parameter is d = h1 - h2; it crosses zero at the bifurcation.
"""
import os
import csv
import numpy as np
from numpy import pi
from model import run_all, decode, P

OUT = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(OUT, exist_ok=True)

A_F, sig_F, A_PV0, sig_PV = P
N = 128
theta = np.linspace(-pi, pi, N, endpoint=False)


def bump_heights(prof):
    """Return (h1, h2): peak E rate at theta1=0 and theta2=0.9."""
    d1 = np.abs((theta - 0.0 + pi) % (2 * pi) - pi)
    d2 = np.abs((theta - 0.9 + pi) % (2 * pi) - pi)
    h1 = float(prof[d1 < 0.4].max())
    h2 = float(prof[d2 < 0.4].max())
    return h1, h2


def capture_fraction(dec, t2=0.9):
    d1 = np.abs((dec - 0.0 + pi) % (2 * pi) - pi)
    d2 = np.abs((dec - t2 + pi) % (2 * pi) - pi)
    return float(np.mean(d1 < d2))


def main():
    grid = np.round(np.arange(1.12, 1.045, -0.002), 4)  # 1.12 down to 1.05
    rows = []
    for apv in grid:
        prof_all = run_all(0.9, A_F, sig_F, apv, sig_PV, K=120, seed0=0)
        prof = prof_all.mean(axis=0)
        h1, h2 = bump_heights(prof)
        dec = np.array([decode(prof_all[k]) for k in range(prof_all.shape[0])])
        cap = capture_fraction(dec, 0.9)
        b = (0.9 - dec + pi) % (2 * pi) - pi
        rows.append((float(apv), h1, h2, h1 - h2, cap, float(np.mean(b))))

    with open(os.path.join(OUT, 'bifurcation_fine.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['A_PV', 'h1_memory', 'h2_stimulus', 'h1_minus_h2', 'capture_frac', 'bias_mean'])
        for r in rows:
            w.writerow([f'{r[0]:.4f}', f'{r[1]:.6f}', f'{r[2]:.6f}', f'{r[3]:+.6f}',
                        f'{r[4]:.4f}', f'{r[5]:+.6f}'])

    print(f'{"A_PV":>8s} {"h1(mem)":>10s} {"h2(stim)":>10s} {"h1-h2":>10s} {"capture%":>9s} {"bias":>10s}')
    for r in rows:
        print(f'{r[0]:>8.4f} {r[1]:>10.4f} {r[2]:>10.4f} {r[3]:>+10.4f} {r[4]*100:>8.1f}% {r[5]:>+10.4f}')

    # find crossing of h1-h2
    d = np.array([r[3] for r in rows])
    a = np.array([r[0] for r in rows])
    cross = np.where(np.diff(np.sign(d)) != 0)[0]
    if len(cross):
        i = cross[0]
        x0, x1 = a[i], a[i + 1]
        y0, y1 = d[i], d[i + 1]
        apv_c = x0 - y0 * (x1 - x0) / (y1 - y0)
        print(f'\nBump-height crossing (saddle-node) A_PV* = {apv_c:.4f}  '
              f'(baseline A_PV=1.5 -> critical at {apv_c/1.5:.1%} of baseline)')
    else:
        print('\nNo crossing in scanned range')

    print(f'\nSaved results/bifurcation_fine.csv')


if __name__ == '__main__':
    main()
