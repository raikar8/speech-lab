"""
title: Linear prediction with Levinson–Durbin, and formants from LPC roots
week: 3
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
    raise NotImplementedError  # TODO: implement


def levinson(r, p):
    raise NotImplementedError  # TODO: implement


def lpc(x, p):
    raise NotImplementedError  # TODO: implement


def formants(a, sr, max_bw=400):
    raise NotImplementedError  # TODO: implement
