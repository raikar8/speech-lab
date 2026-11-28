"""
title: Quantisation, dBFS and the 6 dB-per-bit rule
week: 1
day: 4
level: easy
time: 25
tags: numpy, quantisation, decibel
core: no

* `quantize(x, bits)` — round a float signal in [−1, 1) to a uniform mid-tread grid with step `2 / 2**bits`, then clip
  to the representable range `[−1, 1 − step]`. Return floats.
* `snr_db(ref, est)` — `10·log10(Σ ref² / Σ (est − ref)²)`.
* `dbfs(x)` — RMS level in dB relative to full scale: `20·log10(rms(x) + 1e-20)`, where rms is the root mean square
  (a full-scale square wave is 0 dBFS, a full-scale sine about −3 dBFS).
* `bits_needed(snr_target_db)` — smallest integer number of bits whose rule-of-thumb SNR `6.02·b + 1.76` reaches the
  target.
"""
import numpy as np


def quantize(x, bits):
    step = 2.0 / 2 ** bits
    return np.clip(np.round(np.asarray(x, float) / step) * step, -1.0, 1.0 - step)


def snr_db(ref, est):
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    return float(10 * np.log10(np.sum(ref ** 2) / (np.sum((est - ref) ** 2) + 1e-20)))


def dbfs(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.asarray(x, float) ** 2)) + 1e-20))


def bits_needed(snr_target_db):
    return int(np.ceil((snr_target_db - 1.76) / 6.02))
