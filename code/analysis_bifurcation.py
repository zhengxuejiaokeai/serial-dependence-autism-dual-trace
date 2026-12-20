# -*- coding: utf-8 -*-
"""
Bifurcation analysis: the repulsion -> capture transition in serial dependence
as a function of PV (parvalbumin) inhibitory strength A_PV.

At large feature differences (Delta = 0.9 rad) the decoded representation flips
discontinuously from "correct" (weak repulsion, bias < 0) to "captured by the
previous stimulus" (bias ~ +0.9 rad) at a critical PV strength A_PV*. This is a
winner-take-all / bistable transition between two competing bumps (the stimulus
bump at theta2 and the memory-trace bump at theta1), analogous to a first-order
(saddle-node) bifurcation. The critical value A_PV* defines a critical E/I ratio
below which serial dependence reverses sign.

Outputs:
  results/bifurcation_sweep.csv      columns: A_PV, att_mean, rep_mean, capture_frac, rep_std
  figures/Fig_bifurcation.png        four-panel bifurcation figure
"""
import os
import csv
import numpy as np
from numpy import pi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import run_all, decode, P

OUT = os.path.join(os.path.dirname(__file__), '..', 'results')
FIG = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

A_F, sig_F, A_PV0, sig_PV = P   # 2.0, 0.25, 1.5, 0.45

BLUE = '#2471a3'
RED = '#c0392b'
PURPLE = '#7d3c98'


# ----------------------------------------------------------------------------
# per-realization decode helpers
# ----------------------------------------------------------------------------
def decode_all(prof, half=0.3):
    K = prof.shape[0]
    return np.array([decode(prof[k], half=half) for k in range(K)])


def bias_all(t2, A_PV, K=200, seed0=0):
    """Per-realization bias for stimulus S2 at theta2 (theta1 = 0)."""
    prof = run_all(t2, A_F, sig_F, A_PV, sig_PV, K=K, seed0=seed0)
    dec = decode_all(prof)
    b = (t2 - dec + pi) % (2 * pi) - pi
    return b, dec


def capture_fraction(dec, t2=0.9):
    """Fraction of realizations whose decode is closer to theta1=0 than theta2=t2."""
    d1 = np.abs((dec - 0.0 + pi) % (2 * pi) - pi)
    d2 = np.abs((dec - t2 + pi) % (2 * pi) - pi)
    return float(np.mean(d1 < d2))


def sweep(A_PV_grid, K=60, seed0=0):
    rows = []
    for apv in A_PV_grid:
        b_att, _ = bias_all(0.3, apv, K=K, seed0=seed0)
        b_rep, dec_rep = bias_all(0.9, apv, K=K, seed0=seed0)
        rows.append((float(apv),
                     float(np.mean(b_att)),
                     float(np.mean(b_rep)),
                     capture_fraction(dec_rep, 0.9),
                     float(np.std(b_rep))))
    return np.array(rows)  # A_PV, att_mean, rep_mean, capture_frac, rep_std


def find_critical(res):
    """A_PV* = capture fraction crosses 0.5 (interpolated)."""
    apv, frac = res[:, 0], res[:, 3]
    below = frac < 0.5
    idx = np.where(below[1:] != below[:-1])[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    x0, x1 = apv[i], apv[i + 1]
    y0, y1 = frac[i], frac[i + 1]
    return float(x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0))


def main():
    # ---- fine sweep of A_PV ----
    grid = np.round(np.arange(1.55, 0.195, -0.03), 4)
    res = sweep(grid, K=60)
    apv_c = find_critical(res)

    with open(os.path.join(OUT, 'bifurcation_sweep.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['A_PV', 'attraction_d0.3', 'bias_d0.9', 'capture_frac', 'bias_d0.9_std'])
        for row in res:
            w.writerow([f'{row[0]:.4f}', f'{row[1]:+.6f}', f'{row[2]:+.6f}',
                        f'{row[3]:.4f}', f'{row[4]:+.6f}'])

    print('=' * 72)
    print('Bifurcation sweep (bias, rad; positive = attraction toward theta1)')
    print('=' * 72)
    print(f'{"A_PV":>8s} {"att d=0.3":>12s} {"bias d=0.9":>12s} {"capture%":>9s} {"std d=0.9":>10s}')
    for row in res:
        print(f'{row[0]:>8.2f} {row[1]:>+12.5f} {row[2]:>+12.5f} {row[3]*100:>8.1f}% {row[4]:>+10.5f}')
    print(f'\nCritical A_PV* (capture fraction = 0.5): {apv_c:.4f}' if apv_c
          else '\nNo capture-fraction crossing found in swept range')

    # ---- bistability at A_PV* ----
    if apv_c is not None:
        b_rep, dec_rep = bias_all(0.9, apv_c, K=400, seed0=1)
        cap = capture_fraction(dec_rep, 0.9)
        print(f'At A_PV*={apv_c:.4f}: capture fraction {cap:.3f} '
              f'(bimodal -> bistable), bias mean {np.mean(b_rep):+.4f}, std {np.std(b_rep):.4f}')

    # ---- E profiles above / below the transition (two-bump competition) ----
    prof_high = run_all(0.9, A_F, sig_F, 1.5, sig_PV, K=40, seed0=0).mean(axis=0)
    prof_low = run_all(0.9, A_F, sig_F, 1.0, sig_PV, K=40, seed0=0).mean(axis=0)

    # ---- figure ----
    theta = np.linspace(-pi, pi, 128, endpoint=False)

    fig = plt.figure(figsize=(11, 8.5))

    # (a) bias vs A_PV
    ax = fig.add_subplot(2, 2, 1)
    ax.plot(res[:, 0], res[:, 2], 'o-', color=RED, ms=4, lw=1.6,
            label='bias @ Δ=0.9 rad (repulsion → capture)')
    ax.plot(res[:, 0], res[:, 1], 's-', color=BLUE, ms=4, lw=1.6,
            label='bias @ Δ=0.3 rad (attraction)')
    ax.axhline(0, color='k', lw=0.7)
    if apv_c is not None:
        ax.axvline(apv_c, color='gray', ls='--', lw=1.2)
        ax.text(apv_c, 0.82, f'  A_PV* = {apv_c:.2f}', color='gray', fontsize=9)
    ax.set_xlabel('PV strength A_PV  (↓ = E/I ratio ↑)')
    ax.set_ylabel('serial-dependence bias (rad)')
    ax.set_title('(a) Discontinuous repulsion → capture transition', fontsize=10)
    ax.legend(fontsize=8, loc='lower left')

    # (b) capture fraction (order parameter)
    ax = fig.add_subplot(2, 2, 2)
    ax.plot(res[:, 0], res[:, 3] * 100, 'o-', color=PURPLE, ms=4, lw=1.6)
    ax.axhline(50, color='k', lw=0.7)
    if apv_c is not None:
        ax.axvline(apv_c, color='gray', ls='--', lw=1.2)
    ax.set_xlabel('PV strength A_PV  (↓ = E/I ratio ↑)')
    ax.set_ylabel('fraction of trials captured by prior stimulus (%)')
    ax.set_title('(b) Order parameter: bistable crossing at A_PV*', fontsize=10)
    ax.set_ylim(-2, 102)

    # (c) bistability histogram at A_PV*
    ax = fig.add_subplot(2, 2, 3)
    if apv_c is not None:
        ax.hist(dec_rep, bins=40, color='#aeb6bf', edgecolor='k', linewidth=0.4)
        ax.axvline(0.0, color=RED, ls='--', lw=1.0, label='θ1 (prior stimulus)')
        ax.axvline(0.9, color=BLUE, ls='--', lw=1.0, label='θ2 (current stimulus)')
        ax.set_xlabel('decoded location (rad)')
        ax.set_ylabel('number of trials')
        ax.set_title(f'(c) Bistability at A_PV* = {apv_c:.2f}: two coexisting attractors',
                     fontsize=10)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, 'critical value not found in swept range', ha='center')

    # (d) E firing-rate profile: which bump wins
    ax = fig.add_subplot(2, 2, 4)
    ax.plot(theta, prof_high, color=BLUE, lw=1.6, label='A_PV = 1.5 (repulsion)')
    ax.plot(theta, prof_low, color=RED, lw=1.6, label='A_PV = 1.0 (capture)')
    ax.axvline(0.0, color='gray', ls=':', lw=1.0)
    ax.axvline(0.9, color='gray', ls=':', lw=1.0)
    ax.set_xlabel('feature θ (rad)')
    ax.set_ylabel('E firing rate r_E(θ)')
    ax.set_title('(d) Two-bump competition: stimulus bump (θ2) vs memory bump (θ1)',
                 fontsize=10)
    ax.legend(fontsize=8)

    fig.suptitle('A critical E/I ratio separates repulsion from capture in serial dependence',
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(FIG, 'Fig_bifurcation.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f'\nSaved results/bifurcation_sweep.csv and figures/Fig_bifurcation.png')


if __name__ == '__main__':
    main()
