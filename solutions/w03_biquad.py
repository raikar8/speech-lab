"""
title: Parametric EQ — RBJ biquads in direct form II transposed
week: 3
day: 2
level: easy
time: 30
tags: numpy, filters, biquad, eq, real-time
core: yes

* `peaking_coeffs(f0, q, gain_db, fs)` — the Audio EQ Cookbook peaking filter: with `A = 10**(gain_db/40)`,
  `w0 = 2π f0/fs`, `alpha = sin(w0)/(2q)`: `b = [1+alpha·A, −2cos w0, 1−alpha·A]`,
  `a = [1+alpha/A, −2cos w0, 1−alpha/A]`. Return `(b, a)` as float arrays **normalised so a[0] = 1**.
* `biquad_df2t(b, a, x, state=None)` — filter `x` sample by sample with direct form II transposed
  (`y = b0·x + s1; s1 = b1·x − a1·y + s2; s2 = b2·x − a2·y`). `state` is `(s1, s2)` (zeros if None). Return
  `(y, (s1, s2))` so that filtering a signal in blocks, passing the state along, equals filtering it in one go.
* `cascade(sections, x)` — apply a list of `(b, a)` sections in series (fresh state for each section).
"""
import numpy as np


def peaking_coeffs(f0, q, gain_db, fs):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A])
    return b / a[0], a / a[0]


def biquad_df2t(b, a, x, state=None):
    s1, s2 = (0.0, 0.0) if state is None else state
    y = np.zeros(len(x))
    for n, xn in enumerate(np.asarray(x, float)):
        yn = b[0] * xn + s1
        s1 = b[1] * xn - a[1] * yn + s2
        s2 = b[2] * xn - a[2] * yn
        y[n] = yn
    return y, (s1, s2)


def cascade(sections, x):
    y = np.asarray(x, float)
    for b, a in sections:
        y, _ = biquad_df2t(b, a, y)
    return y
