"""
title: Q15 fixed-point arithmetic and a saturating FIR filter
week: 19
day: 5
level: medium
time: 45
tags: numpy, fixed-point, embedded, dsp
core: yes

Q15: int16 value v represents v / 32768. Use int64 NumPy arrays for intermediate maths.

* `to_q15(x)` — `round(x·32768)` saturated to [−32768, 32767] (int64 array).
* `from_q15(q)` — `q / 32768` as float.
* `sat16(v)` — clip to [−32768, 32767].
* `q15_mul(a, b)` — `sat16((a·b + 2**14) >> 15)` (round half up, then saturate; note −1 × −1 must saturate to 32767).
* `fir_q15(x_q, h_q)` — FIR filter in fixed point: accumulate `Σ h_q[k]·x_q[n−k]` in 64-bit (Q30), then round, shift by
  15 and saturate once at the end (the DSP way: wide accumulator, one requantisation). Output length = len(x_q).
* `wrap16(v)` — two's-complement wrap-around to int16 range (what happens without saturation).
"""
import numpy as np


def to_q15(x):
    return np.clip(np.round(np.asarray(x, float) * 32768), -32768, 32767).astype(np.int64)


def from_q15(q):
    return np.asarray(q, float) / 32768


def sat16(v):
    return np.clip(np.asarray(v, np.int64), -32768, 32767)


def q15_mul(a, b):
    p = np.asarray(a, np.int64) * np.asarray(b, np.int64)
    return sat16((p + (1 << 14)) >> 15)


def fir_q15(x_q, h_q):
    acc = np.convolve(np.asarray(x_q, np.int64), np.asarray(h_q, np.int64))[:len(x_q)]
    return sat16((acc + (1 << 14)) >> 15)


def wrap16(v):
    return ((np.asarray(v, np.int64) + 32768) % 65536) - 32768
