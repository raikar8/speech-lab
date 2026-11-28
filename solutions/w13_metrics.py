"""
title: Enhancement metrics — SNR, segmental SNR and SI-SDR
week: 13
day: 5
level: easy
time: 30
tags: numpy, metrics, enhancement
core: yes

* `snr(ref, est)` — `10·log10(Σref² / Σ(est − ref)²)`.
* `seg_snr(ref, est, frame=512, lo=-10, hi=35)` — mean over non-overlapping full frames of the per-frame SNR, each
  clipped to [lo, hi] (add 1e-20 to the error energy and inside the log).
* `si_sdr(ref, est)` — zero-mean both signals; project: `alpha = <est, ref>/<ref, ref>`, target `t = alpha·ref`,
  noise `e = est − t`; return `10·log10(Σt²/Σe²)`.
* `improvement(ref, noisy, enhanced, metric)` — `metric(ref, enhanced) − metric(ref, noisy)`.

SI-SDR must be invariant to rescaling `est`; SNR is not (tests check).
"""
import numpy as np


def snr(ref, est):
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    return float(10 * np.log10(np.sum(ref ** 2) / (np.sum((est - ref) ** 2) + 1e-20)))


def seg_snr(ref, est, frame=512, lo=-10, hi=35):
    n = (min(len(ref), len(est)) // frame) * frame
    R = np.asarray(ref[:n], float).reshape(-1, frame)
    E = np.asarray(est[:n], float).reshape(-1, frame) - R
    s = 10 * np.log10(np.sum(R ** 2, 1) / (np.sum(E ** 2, 1) + 1e-20) + 1e-20)
    return float(np.mean(np.clip(s, lo, hi)))


def si_sdr(ref, est):
    r = np.asarray(ref, float) - np.mean(ref)
    e = np.asarray(est, float) - np.mean(est)
    alpha = np.dot(e, r) / (np.dot(r, r) + 1e-20)
    t = alpha * r
    return float(10 * np.log10(np.sum(t ** 2) / (np.sum((e - t) ** 2) + 1e-20)))


def improvement(ref, noisy, enhanced, metric):
    return metric(ref, enhanced) - metric(ref, noisy)
