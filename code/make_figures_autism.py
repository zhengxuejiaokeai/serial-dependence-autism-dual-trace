# -*- coding: utf-8 -*-
"""
Generate all figures (Fig1-Fig10) for the autism manuscript.

Run:  python make_figures_autism.py
Output: ../figures/FigN_*.png
"""
import os
import numpy as np
from numpy import pi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch

import model
from model import (bias, emp, P, N, theta, dtheta, dt, noise_amp,
                   tau_E, tau_PV, tau_F, k_norm, stim_amp, stim_sigma)

OUT = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(OUT, exist_ok=True)
model._init()
F_EE = model.F_EE
F_EPV = model.F_EPV
F_EF = model.F_EF
J_EE = model.J_EE
_kernel = model._kernel
_stim_field = model._stim_field

YB = (-0.06, 0.10)   # shared y-axis for the bias-vs-delta figures


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    from PIL import Image
    Image.open(path).convert('RGB').save(path)
    print('saved', name)


# =====================================================================
# Fig1: schematic (circuit + task + autism mapping)
# =====================================================================
def fig1():
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8),
                             gridspec_kw={'width_ratios': [1.0, 0.95, 1.1]})

    def _lbl(ax, x, y, s, color='k', fs=8.5, ha='center'):
        return ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va='center',
                       zorder=6, bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.5))

    # ---- Panel A: circuit ----
    ax = axes[0]; ax.axis('off')
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect('equal')

    def node(x, y, r, label, color):
        ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor='k', lw=1.6, zorder=3))
        ax.text(x, y, label, ha='center', va='center', fontsize=12,
                fontweight='bold', color='white', zorder=4)

    def arrow(p1, p2, color, rad=0.0):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=15,
                                     color=color, lw=2.2, zorder=2,
                                     connectionstyle='arc3,rad=%s' % rad))

    node(5.0, 7.4, 1.05, 'E', '#4c72b0')
    node(2.0, 2.2, 1.05, 'PV', '#c44e52')
    node(8.0, 2.2, 1.05, 'F', '#55a868')

    # E <-> PV : two curved arrows bending apart
    arrow((4.2, 6.35), (2.9, 3.15), '#c44e52', rad=0.25)      # E -> PV
    arrow((1.75, 3.05), (3.85, 6.55), '#c44e52', rad=0.25)    # PV -> E
    _lbl(ax, 2.55, 5.2, 'E→PV', '#c44e52')
    _lbl(ax, 3.0, 4.15, 'PV→E\n(wide, repulsion)', '#c44e52', fs=8)

    # E <-> F
    arrow((5.8, 6.35), (7.1, 3.15), '#55a868', rad=0.25)      # E -> F
    arrow((8.25, 3.05), (6.15, 6.55), '#55a868', rad=0.25)    # F -> E
    _lbl(ax, 7.45, 5.2, 'E→F', '#55a868')
    _lbl(ax, 7.0, 4.15, 'F→E\n(narrow, attraction)', '#55a868', fs=8)

    # recurrent self-excitation
    arrow((5.4, 8.3), (6.25, 8.3), '#4c72b0', rad=-0.5)
    _lbl(ax, 6.65, 9.05, 'recurrent E↔E', '#4c72b0', fs=8)

    ax.set_title('A   Circuit (E / PV / F)', fontsize=12, loc='left', pad=8)

    # ---- Panel B: task ----
    ax = axes[1]; ax.axis('off')
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.text(0.0, 9.4, 'B   Two-trial serial-dependence task', fontsize=12, fontweight='bold')
    ax.plot([0.6, 9.4], [6.0, 6.0], color='k', lw=2)
    for x, lbl in [(0.6, 'S1\nθ1'), (3.5, 'ISI'), (6.8, 'S2\nθ2'), (9.4, 'delay')]:
        ax.text(x, 5.2, lbl, ha='center', fontsize=9)
    ax.add_patch(FancyBboxPatch((0.5, 6.3), 1.8, 0.9, boxstyle='round,pad=0.1',
                                facecolor='#4c72b0', alpha=0.25))
    ax.add_patch(FancyBboxPatch((6.7, 6.3), 1.8, 0.9, boxstyle='round,pad=0.1',
                                facecolor='#d62728', alpha=0.25))
    ax.text(0.7, 7.55, '400 ms', fontsize=8, ha='center')
    ax.text(6.9, 7.55, '1200 ms', fontsize=8, ha='center')
    ax.text(5.0, 2.5, 'bias = θ2 − decoded\n(positive = attraction\n toward θ1)', fontsize=9,
            ha='center', va='center', bbox=dict(fc='#f5f5f5', ec='0.5', boxstyle='round,pad=0.4'))

    # ---- Panel C: autism mapping ----
    ax = axes[2]; ax.axis('off')
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.text(0.0, 9.4, 'C   Two autism themes → two traces', fontsize=12, fontweight='bold')
    boxes = [
        (0.5, 6.0, 9.0, 2.0, '#d62728', 'hypo-prior / reduced\nprediction-updating', '↓ F  →  attraction ↓'),
        (0.5, 2.4, 9.0, 2.0, '#9467bd', 'E-I imbalance /\nPV hypofunction', '↓ PV  →  repulsion ↓ , attraction ↑'),
    ]
    for (x, y, w, h, c, t1, t2) in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.15',
                                    facecolor=c, alpha=0.18, edgecolor=c, lw=1.8))
        ax.text(x + w / 2, y + h - 0.6, t1, fontsize=9, ha='center', va='center', fontweight='bold')
        ax.text(x + w / 2, y + 0.6, t2, fontsize=9.5, ha='center', va='center', color=c,
                fontweight='bold')
    ax.text(5.0, 1.0, 'opposite predictions\non the attraction component', fontsize=9,
            ha='center', va='center', style='italic')

    save(fig, 'Fig1_schematic.png')


# =====================================================================
# Fig2: baseline dynamics (reused from the original model)
# =====================================================================
def _stim(t, on, off, loc):
    return _stim_field(loc, stim_amp, stim_sigma) * (1.0 if on <= t < off else 0.0)


def single_trial(theta1=0.0, theta2=0.5):
    rng = np.random.default_rng(0)
    U_E = np.zeros(N); U_PV = np.zeros(N); U_F = np.zeros(N)
    rec = dict(t=[], E1=[], E2=[], PV1=[], PV2=[], F1=[], F2=[])
    i1 = int(round((theta1 + pi) / (2 * pi) * N)) % N
    i2 = int(round((theta2 + pi) / (2 * pi) * N)) % N
    J_F = _kernel(0.25, 2.0); J_PV = _kernel(0.45, 1.5)
    F_F = np.fft.fft(J_F); F_PV = np.fft.fft(J_PV)
    for t in range(1400):
        I = _stim(t, 0, 200, theta1) + _stim(t, 800, 1400, theta2)
        u = np.maximum(U_E, 0)
        r_E = u**2 / (1.0 + k_norm * np.sum(u**2) * dtheta)
        r_PV = np.maximum(U_PV, 0); r_F = np.maximum(U_F, 0)
        U_E += (-U_E + np.fft.ifft(F_EE * np.fft.fft(r_E)).real
                + np.fft.ifft(F_F * np.fft.fft(r_F)).real
                - np.fft.ifft(F_PV * np.fft.fft(r_PV)).real
                + I + noise_amp * rng.standard_normal(N)) / tau_E * dt
        U_PV += (-U_PV + np.fft.ifft(F_EPV * np.fft.fft(r_E)).real) / tau_PV * dt
        U_F += (-U_F + np.fft.ifft(F_EF * np.fft.fft(r_E)).real) / tau_F * dt
        if t % 20 == 0:
            rec['t'].append(t)
            rec['E1'].append(r_E[i1]); rec['E2'].append(r_E[i2])
            rec['PV1'].append(r_PV[i1]); rec['PV2'].append(r_PV[i2])
            rec['F1'].append(r_F[i1]); rec['F2'].append(r_F[i2])
    return rec


def fig2():
    r = single_trial()
    t = np.array(r['t']) * dt / 1000.0
    fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
    for ax, (title, k1, k2, c) in zip(axes, [('E (excitatory)', 'E1', 'E2', '#4c72b0'),
                                             ('PV (slow adaptation)', 'PV1', 'PV2', '#c44e52'),
                                             ('F (slow excitatory trace)', 'F1', 'F2', '#55a868')]):
        ax.plot(t, r[k1], color=c, lw=2, label='at θ1 (previous)')
        ax.plot(t, r[k2], color=c, ls='--', lw=2, label='at θ2 (current)')
        ax.set_ylabel('rate'); ax.set_title(title, fontsize=10); ax.legend(fontsize=8)
        ax.axvspan(0, 0.4, color='#4c72b0', alpha=0.08); ax.axvspan(1.6, 2.8, color='#d62728', alpha=0.08)
    axes[-1].set_xlabel('time (s)')
    fig.tight_layout(); save(fig, 'Fig2_dynamics.png')


# =====================================================================
# Fig3: serial dependence with two empirical benchmarks
# =====================================================================
def fig3():
    D = np.linspace(-1.6, 1.6, 33)
    m = [bias(d, *P, K=40) for d in D]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.plot(D, m, 'o-', color='#1f77b4', ms=5, label='Model (E-PV-F)')
    ax.plot(D, [emp(d, 2.2, 25.0) for d in D], '--', color='#d62728', lw=2.5, label='Empirical DoG, 2.2° peak')
    ax.plot(D, [emp(d, 1.0, 25.0) for d in D], '--', color='#ff7f0e', lw=2.0, label='Empirical DoG, ~1° peak')
    ax.axhline(0, color='k', lw=0.6); ax.axvline(0, color='k', lw=0.6)
    ax.set_ylim(YB); ax.set_xlabel('Δ (rad)'); ax.set_ylabel('Bias (rad)')
    ax.set_title('Serial dependence: model vs two empirical benchmarks'); ax.legend(fontsize=8)
    fig.tight_layout(); save(fig, 'Fig3_serial_dependence.png')


# =====================================================================
# Fig4: dissociation
# =====================================================================
def fig4():
    D = np.linspace(-1.6, 1.6, 25)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for label, p, c in [('Full (E-PV-F)', P, '#1f77b4'),
                        ('PV blocked', (P[0], P[1], 0.0, P[3]), '#d62728'),
                        ('F blocked', (0.0, P[1], P[2], P[3]), '#2ca02c')]:
        ax.plot(D, [bias(d, *p, K=40) for d in D], 'o-', ms=4, color=c, label=label)
    ax.axhline(0, color='k', lw=0.6); ax.axvline(0, color='k', lw=0.6)
    ax.set_ylim(YB); ax.set_xlabel('Δ (rad)'); ax.set_ylabel('Bias (rad)')
    ax.set_title('Inactivation dissociates the two components'); ax.legend(fontsize=8)
    fig.tight_layout(); save(fig, 'Fig4_dissociation.png')


# =====================================================================
# Fig5: phase diagram (annotated with the two autism hypotheses)
# =====================================================================
def fig5():
    grid = np.array([0.0, 1.0, 2.0, 3.0])
    attr = np.zeros((4, 4)); repu = np.zeros((4, 4))
    for i, As in enumerate(grid):
        for j, Ap in enumerate(grid):
            attr[i, j] = bias(0.3, As, P[1], Ap, P[3], K=40)
            repu[i, j] = -bias(0.9, As, P[1], Ap, P[3], K=40)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, data, ttl in [(axes[0], attr, 'Attraction (bias @ Δ=0.3)'),
                          (axes[1], repu, 'Repulsion (−bias @ Δ=0.9)')]:
        im = ax.imshow(data, origin='lower', cmap='RdBu_r', aspect='auto',
                       vmin=-0.5, vmax=0.5, extent=[-0.5, 3.5, -0.5, 3.5])
        ax.set_xlabel('PV strength (A_PV)'); ax.set_ylabel('F strength (A_F)')
        ax.set_title(ttl, fontsize=10); ax.set_xticks(grid); ax.set_yticks(grid)
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04)
    # annotate the two autism themes on the attraction panel
    ax = axes[0]
    ax.annotate('hypo-prior\n(↓ F)', xy=(1.5, 1.0), xytext=(2.5, 0.35),
                fontsize=9, ha='center', va='center', color='#d62728', fontweight='bold',
                bbox=dict(fc='white', ec='none', alpha=0.85, pad=1),
                arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.6))
    ax.annotate('E-I imbalance\n(↓ PV)', xy=(1.0, 2.0), xytext=(0.5, 3.2),
                fontsize=9, ha='center', va='center', color='#9467bd', fontweight='bold',
                bbox=dict(fc='white', ec='none', alpha=0.85, pad=1),
                arrowprops=dict(arrowstyle='->', color='#9467bd', lw=1.6))
    ax.plot(1.5, 2.0, 'ko', ms=8, mfc='none', mew=2)
    ax.text(1.5, 2.35, 'intact', fontsize=8, color='k', ha='center',
            bbox=dict(fc='white', ec='none', alpha=0.85, pad=1))
    fig.suptitle('Phase diagram: the two autism hypotheses move the operating point in opposite directions', fontsize=11)
    fig.tight_layout(); save(fig, 'Fig5_phase_diagram.png')


# =====================================================================
# Fig6: model comparison
# =====================================================================
def fig6():
    D = np.linspace(0.05, 1.2, 22)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.plot(D, [bias(d, *P, K=40) for d in D], 'o-', color='#1f77b4', lw=2, label='Dual-trace (attraction+repulsion)')
    ax.plot(D, [emp(d, 2.0, 25.0) for d in D], '--', color='#9467bd', lw=2, label='Bayesian prior (attraction only)')
    ax.plot(D, [bias(d, P[0], P[1], 0.0, P[3], K=40) for d in D], 's--', color='#2ca02c', lw=1.5, label='F only (attraction)')
    ax.plot(D, [bias(d, 0.0, P[1], P[2], P[3], K=40) for d in D], '^--', color='#d62728', lw=1.5, label='PV only (repulsion)')
    ax.axhline(0, color='k', lw=0.6); ax.set_ylim(YB)
    ax.set_xlabel('Δ (rad)'); ax.set_ylabel('Bias (rad)')
    ax.set_title('Only the dual-trace model reproduces both signs'); ax.legend(fontsize=8)
    fig.tight_layout(); save(fig, 'Fig6_model_comparison.png')


# =====================================================================
# Fig7: out-of-sample sign prediction
# =====================================================================
def fig7():
    names = ['Dual-trace', 'Bayesian prior', 'F-only', 'PV-only']
    pred03 = [bias(0.3, 2.0, 0.25, 1.5, 0.45, K=40), emp(0.3, 2.2, 25.0),
              bias(0.3, 2.0, 0.25, 0.0, 0.45, K=40), bias(0.3, 0.0, 0.25, 1.5, 0.45, K=40)]
    pred09 = [bias(0.9, 2.0, 0.25, 1.5, 0.45, K=40), emp(0.9, 2.2, 25.0),
              bias(0.9, 2.0, 0.25, 0.0, 0.45, K=40), bias(0.9, 0.0, 0.25, 1.5, 0.45, K=40)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, vals, ttl, cs in [(axes[0], pred03, 'Δ=0.3 rad (attraction; correct = +)', +1),
                              (axes[1], pred09, 'Δ=0.9 rad (repulsion; correct = −)', -1)]:
        colors = ['#1f77b4' if (v > 0) == (cs > 0) else '#d62728' for v in vals]
        bars = ax.bar(range(len(names)), vals, color=colors)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8, rotation=15)
        ax.set_title(ttl, fontsize=10); ax.set_ylabel('Predicted bias (rad)')
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.008 if v >= 0 else -0.02), f'{v:+.3f}',
                    ha='center', fontsize=8, bbox=dict(fc='white', ec='none', alpha=0.85, pad=1))
    fig.suptitle('Out-of-sample sign prediction: only the dual-trace model gets both signs right', fontsize=11)
    fig.tight_layout(); save(fig, 'Fig7_model_selection.png')


# =====================================================================
# Fig8: autism lesions (the novel core result)
# =====================================================================
def fig8():
    D = np.linspace(0.05, 1.2, 22)
    intact = [bias(d, 2.0, 0.25, 1.5, 0.45, K=40) for d in D]
    hypo = [bias(d, 1.0, 0.25, 1.5, 0.45, K=40) for d in D]
    ei_mild = [bias(d, 2.0, 0.25, 1.0, 0.45, K=40) for d in D]
    ei_sev = [bias(d, 2.0, 0.25, 0.5, 0.45, K=40) for d in D]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel A: bias vs delta
    ax1.plot(D, intact, 'o-', color='#1f77b4', lw=2, label='Intact')
    ax1.plot(D, hypo, '^-', color='#d62728', lw=1.8, label='hypo-prior (F↓, A_F=1.0)')
    ax1.plot(D, ei_mild, 's-', color='#9467bd', lw=1.8, label='E-I imbalance (PV↓, A_PV=1.0)')
    ax1.plot(D, ei_sev, 'D-', color='#8c564b', lw=1.5, label='E-I severe (PV↓, A_PV=0.5)')
    ax1.axhline(0, color='k', lw=0.6)
    ax1.set_ylim(-0.05, 1.0)
    ax1.set_xlabel('Δ (rad)'); ax1.set_ylabel('Bias (rad)')
    ax1.set_title('Opposite signatures on the two traces')
    ax1.legend(fontsize=8, loc='upper left')

    # Panel B: double dissociation (component-wise)
    labels = ['attraction\n(Δ=0.3)', 'repulsion\n(Δ=0.9)']
    x = np.arange(2)
    w = 0.2
    cases = [('Intact', '#1f77b4', [bias(0.3, 2.0, 0.25, 1.5, 0.45, K=40), bias(0.9, 2.0, 0.25, 1.5, 0.45, K=40)]),
             ('hypo-prior (F↓)', '#d62728', [bias(0.3, 1.0, 0.25, 1.5, 0.45, K=40), bias(0.9, 1.0, 0.25, 1.5, 0.45, K=40)]),
             ('E-I (PV↓)', '#9467bd', [bias(0.3, 2.0, 0.25, 1.0, 0.45, K=40), bias(0.9, 2.0, 0.25, 1.0, 0.45, K=40)])]
    for i, (name, c, vals) in enumerate(cases):
        ax2.bar(x + (i - 1) * w, vals, w, color=c, label=name)
    ax2.axhline(0, color='k', lw=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_ylabel('Bias (rad)')
    ax2.set_ylim(-0.1, 1.0)
    ax2.set_title('F↓ hits attraction; PV↓ hits (and reverses) repulsion')
    ax2.legend(fontsize=8, loc='upper left')

    fig.suptitle('Two autism circuit themes predict opposite serial-dependence changes', fontsize=11)
    fig.tight_layout(); save(fig, 'Fig8_autism_lesions.png')


# =====================================================================
# Fig9: critical E/I bifurcation (repulsion -> capture)
# =====================================================================
def fig9():
    import subprocess
    import sys
    base = os.path.dirname(os.path.abspath(__file__))
    for script in ('analysis_bifurcation.py', 'analysis_bifurcation_fine.py',
                   'make_figure_bifurcation.py'):
        subprocess.run([sys.executable, os.path.join(base, script)], check=True)


# =====================================================================
# Fig10: delay dependence
# =====================================================================
def run_isi(theta2, ISI, K=40, seed0=0):
    J_F = _kernel(0.25, 2.0); J_PV = _kernel(0.45, 1.5)
    F_F = np.fft.fft(J_F); F_PV = np.fft.fft(J_PV)
    rng = np.random.default_rng(seed0)
    U_E = np.zeros((K, N)); U_PV = np.zeros((K, N)); U_F = np.zeros((K, N))
    s2_on = int(200 + ISI / dt)
    T = s2_on + 600
    for t in range(T):
        I = _stim_field(0.0, stim_amp, stim_sigma) * (t < 200) + _stim_field(theta2, stim_amp, stim_sigma) * (s2_on <= t)
        u = np.maximum(U_E, 0)
        r_E = u**2 / (1 + k_norm * np.sum(u**2, axis=1, keepdims=True) * dtheta)
        r_PV = np.maximum(U_PV, 0); r_F = np.maximum(U_F, 0)
        rec = np.fft.ifft(F_EE[None, :] * np.fft.fft(r_E, axis=1), axis=1).real
        att = np.fft.ifft(F_F[None, :] * np.fft.fft(r_F, axis=1), axis=1).real
        rep = np.fft.ifft(F_PV[None, :] * np.fft.fft(r_PV, axis=1), axis=1).real
        U_E += (-U_E + rec + att - rep + I[None, :] + noise_amp * rng.standard_normal((K, N))) / tau_E * dt
        U_PV += (-U_PV + np.fft.ifft(F_EPV[None, :] * np.fft.fft(r_E, axis=1), axis=1).real) / tau_PV * dt
        U_F += (-U_F + np.fft.ifft(F_EF[None, :] * np.fft.fft(r_E, axis=1), axis=1).real) / tau_F * dt
    r = np.maximum(U_E, 0) ** 2
    return np.angle(np.sum(r * np.exp(1j * theta)[None, :], axis=1))


def bias_isi(theta2, ISI, K=40):
    d = run_isi(theta2, ISI, K=K)
    m = float(np.angle(np.mean(np.exp(1j * d))))
    return (theta2 - m + pi) % (2 * pi) - pi


def fig10():
    ISIs = [0, 200, 500, 1000, 1500, 2000, 3000, 5000]
    att = [bias_isi(0.3, isi, K=40) for isi in ISIs]
    rep = [-bias_isi(0.9, isi, K=40) for isi in ISIs]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(np.array(ISIs) / 1000.0, att, 'o-', color='#1f77b4', label='Attraction (Δ=0.3)')
    ax.plot(np.array(ISIs) / 1000.0, rep, 's-', color='#d62728', label='Repulsion (Δ=0.9)')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('Inter-stimulus interval (s)'); ax.set_ylabel('Bias magnitude (rad)')
    ax.set_title('Delay dependence: repulsion decays faster than attraction'); ax.legend()
    fig.tight_layout(); save(fig, 'Fig10_delay_dependence.png')


if __name__ == '__main__':
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    fig8()
    fig9()
    fig10()
    print('All figures saved to', OUT)
