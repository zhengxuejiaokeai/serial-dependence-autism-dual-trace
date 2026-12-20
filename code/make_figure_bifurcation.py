# -*- coding: utf-8 -*-
"""Generate the five-panel bifurcation figure (Fig 9) for the paper."""
import os
import csv
import numpy as np
from numpy import pi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import run_all, P

OUT = os.path.join(os.path.dirname(__file__), '..', 'results')
FIG = os.path.join(os.path.dirname(__file__), '..', 'figures')

A_F, sig_F, A_PV0, sig_PV = P
theta = np.linspace(-pi, pi, 128, endpoint=False)

BLUE = '#2471a3'    # stimulus bump
RED = '#c0392b'     # memory bump / capture
PURPLE = '#7d3c98'
GRAY = '#6b6b6b'


def load(path):
    rows = []
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        for row in r:
            rows.append([float(x) for x in row])
    return np.array(rows), header


fine, fh = load(os.path.join(OUT, 'bifurcation_fine.csv'))
coarse, ch = load(os.path.join(OUT, 'bifurcation_sweep.csv'))
crit, crh = load(os.path.join(OUT, 'critical_ratio.csv'))

APV_C = 1.0709

# E profiles: above / at / below the critical point
profiles = {}
for apv, lab in [(1.5, 'above'), (APV_C, 'at'), (1.0, 'below')]:
    profiles[lab] = run_all(0.9, A_F, sig_F, apv, sig_PV, K=120, seed0=0).mean(axis=0)

fig = plt.figure(figsize=(13.5, 8.8))
gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.32)

# ---- (a) bifurcation diagram: bump heights cross (fold) ----
ax = fig.add_subplot(gs[0, 0])
ax.plot(fine[:, 0], fine[:, 1], 'o-', color=RED, ms=3, lw=1.6,
        label='memory bump h₁ (at θ₁=0)')
ax.plot(fine[:, 0], fine[:, 2], 's-', color=BLUE, ms=3, lw=1.6,
        label='stimulus bump h₂ (at θ₂=0.9)')
ax.axvline(APV_C, color=GRAY, ls='--', lw=1.2)
ax.text(APV_C, 1.02, '  A_PV* = 1.071', color=GRAY, fontsize=8, va='top')
ax.set_xlabel('PV strength A_PV  (decreasing = E/I ratio ↑)')
ax.set_ylabel('E bump height (a.u.)')
ax.set_title('(a) Fold: bumps exchange stability', fontsize=10)
ax.legend(fontsize=7.5, loc='center left')

# ---- (b) behavioral bias jumps discontinuously ----
ax = fig.add_subplot(gs[0, 1])
ax.plot(coarse[:, 0], coarse[:, 2], 'o-', color=RED, ms=3, lw=1.4,
        label='bias @ Δ=0.9 (repulsion → capture)')
ax.plot(coarse[:, 0], coarse[:, 1], 's-', color=BLUE, ms=3, lw=1.4,
        label='bias @ Δ=0.3 (attraction, smooth)')
ax.axhline(0, color='k', lw=0.7)
ax.axvline(APV_C, color=GRAY, ls='--', lw=1.2)
ax.set_xlabel('PV strength A_PV  (decreasing = E/I ratio ↑)')
ax.set_ylabel('serial-dependence bias (rad)')
ax.set_title('(b) Discontinuous sign reversal', fontsize=10)
ax.legend(fontsize=7.5, loc='upper right')

# ---- (c) E profile: which bump wins ----
ax = fig.add_subplot(gs[0, 2])
ax.plot(theta, profiles['above'], color=BLUE, lw=1.6, label='A_PV=1.5 (above A_PV*)')
ax.plot(theta, profiles['at'], color=PURPLE, lw=1.6, label=f'A_PV=1.071 (≈ A_PV*)')
ax.plot(theta, profiles['below'], color=RED, lw=1.6, label='A_PV=1.0 (below A_PV*)')
ax.axvline(0.0, color=GRAY, ls=':', lw=1.0)
ax.axvline(0.9, color=GRAY, ls=':', lw=1.0)
ax.set_xlabel('feature θ (rad)')
ax.set_ylabel('E firing rate r_E(θ)')
ax.set_title('(c) Winner switches at the bifurcation', fontsize=10)
ax.legend(fontsize=7.5)

# ---- (d) order parameter: capture fraction ----
ax = fig.add_subplot(gs[1, 0])
ax.plot(coarse[:, 0], coarse[:, 3] * 100, 'o-', color=PURPLE, ms=3, lw=1.4)
ax.axhline(50, color='k', lw=0.7)
ax.axvline(APV_C, color=GRAY, ls='--', lw=1.2)
ax.set_xlabel('PV strength A_PV  (decreasing = E/I ratio ↑)')
ax.set_ylabel('trials captured by prior stimulus (%)')
ax.set_title('(d) Sharp 0→100% crossing', fontsize=10)
ax.set_ylim(-2, 102)

# ---- (e) critical value is governed by the E/I ratio ----
ax = fig.add_subplot(gs[1, 1:])
af = crit[:, 0]
apv_c = crit[:, 1]
ax.plot(af, apv_c, 'o-', color='#1f618d', ms=5, lw=1.6, label='critical A_PV*')
fit = np.polyfit(af, apv_c, 1)
ax.plot(af, np.polyval(fit, af), '--', color=GRAY, lw=1.2,
        label=f'linear fit (slope {fit[0]:.3f})')
ax.set_xlabel('excitatory-trace strength A_F')
ax.set_ylabel('critical PV strength A_PV*')
ax.set_title('(e) Critical value scales with A_F (E/I ratio A_F/A_PV ≈ 2)', fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.suptitle('A critical E/I ratio separates repulsion from capture in serial dependence',
             fontsize=12.5, y=0.99)
fig.savefig(os.path.join(FIG, 'Fig9_bifurcation.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
from PIL import Image
Image.open(os.path.join(FIG, 'Fig9_bifurcation.png')).convert('RGB').save(os.path.join(FIG, 'Fig9_bifurcation.png'))
print('Saved figures/Fig9_bifurcation.png')
