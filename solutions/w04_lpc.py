"""
title: Linear prediction with Levinson–Durbin, and formants from LPC roots
week: 4
day: 3
level: medium
time: 45
tags: numpy, lpc, speech-production
core: yes

* `autocorr(x, p)` — biased autocorrelation `r[k] = Σ_n x[n]·x[n+k]` for k = 0..p (length p+1).
* `levinson(r, p)` — solve the Yule–Walker equations with the Levinson–Durbin recursion. Return `(a, err)` where
  `a = [1, a1, …, ap]` are the coefficients of the **prediction-error filter** `A(z) = 1 + a1·z⁻¹ + … + ap·z⁻ᵖ` (so the
  predictor is `x̂[n] = −Σ a_i x[n−i]`) and `err` the final prediction-error power.
* `lpc(x, p)` — Hamming-window x (`np.hamming`), then `levinson(autocorr(xw, p), p)`.
* `formants(a, sr, max_bw=400)` — roots of A(z) with positive imaginary part; convert angle → frequency
  `θ·sr/(2π)` and radius → bandwidth `−ln(r)·sr/π`; keep roots with frequency > 90 Hz and bandwidth < max_bw;
  return frequencies sorted ascending (np.ndarray).
"""
import numpy as np


def autocorr(x, p):
    x = np.asarray(x, float)
    return np.array([np.dot(x[: len(x) - k], x[k:]) for k in range(p + 1)])


def levinson(r, p):
    a = np.zeros(p + 1)
    a[0] = 1.0
    err = r[0]
    for i in range(1, p + 1):
        acc = r[i] + np.dot(a[1:i], r[i - 1:0:-1])
        k = -acc / err
        a_prev = a.copy()
        for j in range(1, i):
            a[j] = a_prev[j] + k * a_prev[i - j]
        a[i] = k
        err *= 1 - k * k
    return a, err


def lpc(x, p):
    xw = np.asarray(x, float) * np.hamming(len(x))
    return levinson(autocorr(xw, p), p)


def formants(a, sr, max_bw=400):
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0]
    f = np.angle(roots) * sr / (2 * np.pi)
    bw = -np.log(np.abs(roots)) * sr / np.pi
    keep = (f > 90) & (bw < max_bw)
    return np.sort(f[keep])
