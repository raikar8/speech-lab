"""
title: A noisy, reverberant speech simulator (SNR mixing, synthetic RIR, RT60)
week: 4
day: 5
level: medium
time: 40
tags: numpy, noise, reverberation, data-augmentation
core: yes

* `mix_at_snr(clean, noise, snr_db, active=None)` — scale `noise` (cropped to len(clean)) so that the speech-to-noise
  power ratio equals `snr_db`; if a boolean `active` mask is given, measure speech power only where it's True. Return
  `(mixture, scaled_noise)`.
* `synth_rir(rt60, sr, seed=0)` — length `int(1.2·rt60·sr)`; Gaussian noise multiplied by `exp(−6.9078·t/rt60)` (so the
  *power* decays by 60 dB in rt60 seconds), with a direct-path impulse of amplitude 3 at index 0... set `h[0] = 3.0`.
  Normalise to peak 1.
* `schroeder_db(h)` — energy decay curve: backward cumulative sum of h², normalised to 0 dB at t=0, in dB.
* `estimate_rt60(h, sr)` — fit a straight line (least squares) to the Schroeder curve between −5 and −35 dB and
  extrapolate to −60 dB (the T30 method). Return seconds.
"""
import numpy as np


def mix_at_snr(clean, noise, snr_db, active=None):
    clean = np.asarray(clean, float)
    noise = np.asarray(noise, float)[: len(clean)]
    ps = np.mean(clean[active] ** 2) if active is not None and np.any(active) else np.mean(clean ** 2)
    pn = np.mean(noise ** 2) + 1e-20
    g = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return clean + g * noise, g * noise


def synth_rir(rt60, sr, seed=0):
    rng = np.random.default_rng(seed)
    n = int(1.2 * rt60 * sr)
    t = np.arange(n) / sr
    h = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60)
    h[0] = 3.0
    return h / np.abs(h).max()


def schroeder_db(h):
    e = np.cumsum(np.asarray(h, float)[::-1] ** 2)[::-1]
    return 10 * np.log10(e / e[0] + 1e-30)


def estimate_rt60(h, sr):
    edc = schroeder_db(h)
    t = np.arange(len(edc)) / sr
    sel = (edc <= -5) & (edc >= -35)
    slope, icpt = np.polyfit(t[sel], edc[sel], 1)
    return float(-60.0 / slope)
