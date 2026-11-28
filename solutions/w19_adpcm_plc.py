"""
title: ADPCM with an adaptive step, and pitch-repetition packet-loss concealment
week: 19
day: 1
level: medium
time: 50
tags: numpy, coding, adpcm, plc, real-time
core: yes

* `adpcm_encode(x, bits=4, a=0.9, step0=0.01)` / `adpcm_decode(codes, bits=4, a=0.9, step0=0.01)` — first-order
  predictor ADPCM. With `L = 2**(bits−1)`, keep `prev` (last decoded sample, starts at 0) and `step` (starts at
  `step0`). For each sample: `pred = a·prev`; `c = clip(round((x − pred)/step), −L, L−1)`; decoded `y = pred + c·step`;
  `prev = y`; then adapt: `step = clip(step · M(|c|), 1e-4, 0.5)` with `M(k) = 0.9` for `k < L/2` and
  `M(k) = 1.2 + 0.8·(k − L/2)/max(L/2 − 1, 1)` otherwise (min(|c|, L−1) is used for k). The decoder must reproduce
  the encoder's `y` exactly from the codes alone. Encode returns the int codes; decode returns the float signal.
* `pitch_period(seg, fs=16000, fmin=70, fmax=350)` — lag in samples of the largest normalised autocorrelation
  `r[lag]/r[0]` for lags in `[fs/fmax, fs/fmin]` (integers, inclusive of the lower, exclusive of the upper bound).
* `conceal_frame(history, n, fs=16000)` — synthesise `n` samples to replace a lost frame by repeating the last pitch
  period of `history` (use `pitch_period` on the last 640 samples): `np.tile(history[-T:], …)[:n]`.
"""
import numpy as np


def _mult(k, L):
    return 0.9 if k < L / 2 else 1.2 + 0.8 * (k - L / 2) / max(L / 2 - 1, 1)


def adpcm_encode(x, bits=4, a=0.9, step0=0.01):
    L = 2 ** (bits - 1)
    prev, step = 0.0, step0
    codes = np.zeros(len(x), int)
    for n, xn in enumerate(np.asarray(x, float)):
        pred = a * prev
        c = int(np.clip(np.round((xn - pred) / step), -L, L - 1))
        codes[n] = c
        prev = pred + c * step
        step = float(np.clip(step * _mult(min(abs(c), L - 1), L), 1e-4, 0.5))
    return codes


def adpcm_decode(codes, bits=4, a=0.9, step0=0.01):
    L = 2 ** (bits - 1)
    prev, step = 0.0, step0
    y = np.zeros(len(codes))
    for n, c in enumerate(codes):
        prev = a * prev + c * step
        y[n] = prev
        step = float(np.clip(step * _mult(min(abs(int(c)), L - 1), L), 1e-4, 0.5))
    return y


def pitch_period(seg, fs=16000, fmin=70, fmax=350):
    seg = np.asarray(seg, float) - np.mean(seg)
    r = np.correlate(seg, seg, "full")[len(seg) - 1:]
    lo, hi = int(fs / fmax), int(fs / fmin)
    return lo + int(np.argmax(r[lo:hi] / (r[0] + 1e-12)))


def conceal_frame(history, n, fs=16000):
    T = pitch_period(history[-640:], fs)
    return np.tile(history[-T:], n // T + 2)[:n]
