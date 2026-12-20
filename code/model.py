# -*- coding: utf-8 -*-
"""
Core ring-attractor circuit model for serial dependence.

Populations: excitatory (E), parvalbumin inhibitory (PV), and a slow
excitatory trace (F). The slow excitatory trace produces attraction for
similar features; the slow PV trace produces repulsion for moderate
feature differences.

Two-trial protocol: S1(theta1=0) for 400 ms -> 1200 ms ISI -> S2(theta2)
for 1200 ms. Bias = theta2 - decoded(theta) (positive = attraction).

Conventions match the manuscript:
    bias(t2, A_F, sig_F, A_PV, sig_PV)   (positive = attraction toward theta1)
    emp(d, amp_deg, peak_deg)            empirical DoG (attraction)
"""
import numpy as np
from numpy import pi

DEG = pi / 180
N = 128
theta = np.linspace(-pi, pi, N, endpoint=False)
dtheta = 2 * pi / N
dt = 2.0
ei = np.exp(1j * theta)

# Fixed connectivity and parameters (fitted in the manuscript)
J_EE = None
F_EE = None
J_EPV = None
J_EF = None
F_EPV = None
F_EF = None
tau_E, tau_PV, tau_F = 10.0, 1000.0, 2000.0
k_norm = 0.5
stim_amp, stim_sigma = 2.0, 0.25
noise_amp = 0.0015


def _kernel(sigma, amp):
    d = np.minimum(np.arange(N), N - np.arange(N)) * dtheta
    return amp * np.exp(-d**2 / (2 * sigma**2))


def _stim_field(loc, amp, sigma):
    d = np.abs((theta - loc + pi) % (2 * pi) - pi)
    return amp * np.exp(-d**2 / (2 * sigma**2))


def _init():
    global J_EE, F_EE, J_EPV, J_EF, F_EPV, F_EF
    J_EE = _kernel(0.30, 1.2) - _kernel(0.70, 1.5)   # sub-threshold Mexican hat
    F_EE = np.fft.fft(J_EE)
    J_EPV = _kernel(0.20, 1.0)                        # E -> PV
    J_EF = _kernel(0.20, 1.0)                         # E -> F
    F_EPV = np.fft.fft(J_EPV)
    F_EF = np.fft.fft(J_EF)


def _stim(t, on, off, loc):
    return _stim_field(loc, stim_amp, stim_sigma) * (1.0 if on <= t < off else 0.0)


def run_all(theta2, A_F, sig_F, A_PV, sig_PV=0.45, K=40, seed0=0):
    """Two-trial protocol; returns the per-realization E rate profiles r_E(θ) (K×N)."""
    if J_EE is None:
        _init()
    J_F = _kernel(sig_F, A_F)
    J_PV = _kernel(sig_PV, A_PV)
    F_F = np.fft.fft(J_F)
    F_PV = np.fft.fft(J_PV)
    rng = np.random.default_rng(seed0)
    U_E = np.zeros((K, N))
    U_PV = np.zeros((K, N))
    U_F = np.zeros((K, N))
    for t in range(1400):
        I = _stim(t, 0, 200, 0.0) + _stim(t, 800, 1400, theta2)
        u = np.maximum(U_E, 0)
        r_E = u**2 / (1 + k_norm * np.sum(u**2, axis=1, keepdims=True) * dtheta)
        r_PV = np.maximum(U_PV, 0)
        r_F = np.maximum(U_F, 0)
        rec = np.fft.ifft(F_EE[None, :] * np.fft.fft(r_E, axis=1), axis=1).real
        att = np.fft.ifft(F_F[None, :] * np.fft.fft(r_F, axis=1), axis=1).real
        rep = np.fft.ifft(F_PV[None, :] * np.fft.fft(r_PV, axis=1), axis=1).real
        U_E += (-U_E + rec + att - rep + I[None, :]
                + noise_amp * rng.standard_normal((K, N))) / tau_E * dt
        U_PV += (-U_PV + np.fft.ifft(F_EPV[None, :] * np.fft.fft(r_E, axis=1), axis=1).real) / tau_PV * dt
        U_F += (-U_F + np.fft.ifft(F_EF[None, :] * np.fft.fft(r_E, axis=1), axis=1).real) / tau_F * dt
    r = np.maximum(U_E, 0) ** 2
    return r


def run(theta2, A_F, sig_F, A_PV, sig_PV=0.45, K=40, seed0=0):
    """Two-trial protocol; returns the K-averaged E rate profile r_E(θ)."""
    return run_all(theta2, A_F, sig_F, A_PV, sig_PV, K, seed0).mean(axis=0)


def decode(prof, half=0.3):
    """Winner-take-all decode: circular mean within ±half rad of the profile peak.

    Reports the dominant bump location. Robust to the secondary memory-trace bump
    that the slow excitatory trace leaves at the previous-stimulus location when
    the two stimuli are far apart (a naive full-ring circular mean mixes the two
    bumps and produces a spurious attraction at large feature differences).
    """
    i0 = int(np.argmax(prof))
    c = theta[i0]
    d = np.abs((theta - c + pi) % (2 * pi) - pi)
    w = (d <= half).astype(float)
    return float(np.angle(np.sum(prof * w * ei)))


def bias(t2, A_F, sig_F, A_PV, sig_PV=0.45, K=40):
    """Serial-dependence bias = theta2 - decoded (positive = attraction)."""
    prof = run(t2, A_F, sig_F, A_PV, sig_PV, K=K)
    m = decode(prof)
    return (t2 - m + pi) % (2 * pi) - pi


def emp(d, amp_deg=2.0, peak_deg=25.0):
    """Empirical derivative-of-Gaussian attraction profile."""
    s = peak_deg * DEG
    A = (amp_deg * DEG) / (s * np.exp(-0.5))
    return A * d * np.exp(-d**2 / (2 * s**2))


def rep_doG(d, amp_deg=0.5, peak_deg=50.0):
    """Repulsion component: negative, broader DoG lobe."""
    s = peak_deg * DEG
    A = (amp_deg * DEG) / (s * np.exp(-0.5))
    return -A * d * np.exp(-d**2 / (2 * s**2))


# Fitted parameters (A_F, sig_F, A_PV, sig_PV)
P = (2.0, 0.25, 1.5, 0.45)


if __name__ == "__main__":
    _init()
    print("Attraction (bias @ Δ=0.3):", round(bias(0.3, *P, K=40), 5), "rad")
    print("Repulsion  (bias @ Δ=0.9):", round(bias(0.9, *P, K=40), 5), "rad")
