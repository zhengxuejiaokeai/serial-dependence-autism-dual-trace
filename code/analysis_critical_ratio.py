# -*- coding: utf-8 -*-
"""
Critical E/I ratio: does the repulsion->capture transition depend on the
excitation/inhibition ratio A_F/A_PV rather than on A_PV alone?

For several excitatory-trace strengths A_F, find the critical PV strength A_PV*
at which the memory bump and the stimulus bump cross in height (fold point),
using bisection on the monotone h1 - h2 quantity.
"""
import os
import csv
import numpy as np
from numpy import pi
from model import run_all, P

OUT = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(OUT, exist_ok=True)

A_F0, sig_F, A_PV0, sig_PV = P
N = 128
theta = np.linspace(-pi, pi, N, endpoint=False)


def h1_minus_h2(A_F, A_PV, K=100):
    prof = run_all(0.9, A_F, sig_F, A_PV, sig_PV, K=K, seed0=0).mean(axis=0)
    d1 = np.abs((theta - 0.0 + pi) % (2 * pi) - pi)
    d2 = np.abs((theta - 0.9 + pi) % (2 * pi) - pi)
    h1 = float(prof[d1 < 0.4].max())
    h2 = float(prof[d2 < 0.4].max())
    return h1 - h2


def critical_APV(A_F, lo=0.1, hi=3.0, iters=16, K=100):
    """Bisect A_PV to find h1 - h2 = 0 (monotone decreasing in A_PV)."""
    flo = h1_minus_h2(A_F, lo, K=K)
    fhi = h1_minus_h2(A_F, hi, K=K)
    if flo < 0 and fhi < 0:
        return None  # no capture transition in this range (memory never dominates)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if h1_minus_h2(A_F, mid, K=K) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    A_F_grid = [1.0, 1.5, 2.0, 2.5, 3.0]
    rows = []
    print(f'{"A_F":>6s} {"A_PV*":>10s} {"A_PV*/A_F":>10s}')
    for af in A_F_grid:
        apv_c = critical_APV(af)
        if apv_c is None:
            print(f'{af:>6.2f}  (no transition in [0.1, 3.0])')
            rows.append((af, np.nan, np.nan))
        else:
            print(f'{af:>6.2f} {apv_c:>10.4f} {apv_c/af:>10.4f}')
            rows.append((af, apv_c, apv_c / af))

    with open(os.path.join(OUT, 'critical_ratio.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['A_F', 'A_PV_critical', 'A_PV_over_A_F'])
        for af, apv, r in rows:
            w.writerow([f'{af:.2f}', f'{apv:.4f}' if apv == apv else 'nan',
                        f'{r:.4f}' if r == r else 'nan'])
    print(f'\nSaved results/critical_ratio.csv')


if __name__ == '__main__':
    main()
