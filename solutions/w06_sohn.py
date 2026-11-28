"""
title: Sohn's statistical-model VAD (likelihood ratio + decision-directed SNR)
week: 6
day: 3
level: hard
time: 50
tags: numpy, vad, statistics
core: yes

Input: a power spectrogram `P` of shape `(frames, bins)` (|STFT|²) and an initial noise PSD `lam_n` (bins,).

* `llr_frame(p, lam_n, xi)` — per-bin log-likelihood ratio `log Λk = γk·ξk/(1+ξk) − log(1+ξk)` with
  `γ = min(p/lam_n, 1e4)`; return the **mean over bins**.
* `sohn_vad(P, lam_n, alpha=0.98, xi_min=1e-3, threshold=0.15, beta=0.98)` — process frames in order; for each frame:
  1. `γ = min(p / lam_n, 1e4)`;
  2. decision-directed `ξ = max(α·G_prev²·γ_prev + (1−α)·max(γ−1, 0), xi_min)` where `G_prev = ξ_prev/(1+ξ_prev)` from
     the previous frame and `γ_prev` its γ (for the first frame use `G_prev = 1`, `γ_prev = 1`);
  3. `llr = llr_frame(p, lam_n, ξ)`; decision = `llr > threshold`;
  4. if the frame is non-speech, update `lam_n = β·lam_n + (1−β)·p`.
  Return `(llr array, decisions bool array)`.
"""
import numpy as np


def llr_frame(p, lam_n, xi):
    gamma = np.minimum(p / lam_n, 1e4)
    return float(np.mean(gamma * xi / (1 + xi) - np.log1p(xi)))


def sohn_vad(P, lam_n, alpha=0.98, xi_min=1e-3, threshold=0.15, beta=0.98):
    lam_n = np.asarray(lam_n, float).copy()
    g_prev, gam_prev = np.ones(P.shape[1]), np.ones(P.shape[1])
    llr, dec = np.zeros(len(P)), np.zeros(len(P), bool)
    for m, p in enumerate(P):
        gamma = np.minimum(p / lam_n, 1e4)
        xi = np.maximum(alpha * g_prev ** 2 * gam_prev + (1 - alpha) * np.maximum(gamma - 1, 0), xi_min)
        llr[m] = llr_frame(p, lam_n, xi)
        dec[m] = llr[m] > threshold
        g_prev, gam_prev = xi / (1 + xi), gamma
        if not dec[m]:
            lam_n = beta * lam_n + (1 - beta) * p
    return llr, dec
