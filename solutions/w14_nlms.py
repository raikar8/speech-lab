"""
title: Acoustic echo cancellation with NLMS (sample-by-sample, real time)
week: 14
day: 4
level: medium
time: 45
tags: numpy, aec, adaptive-filter, real-time
core: yes

Implement `class NLMS(taps, mu=0.5, eps=1e-6)`, a streaming echo canceller:

* State: weights `w` (taps,) and a reference buffer `x_buf` (taps,) holding the most recent far-end samples, newest at
  index 0.
* `process(far, mic, adapt=True)` — one sample: shift `far` into `x_buf`, predict `y = w·x_buf`, error `e = mic − y`;
  if `adapt`, update `w += mu·e·x_buf / (x_buf·x_buf + eps)`. Return `e` (the echo-cancelled sample).
* `run(far, mic, taps, mu, freeze=None)` — process whole arrays (freeze: optional boolean array, True = don't adapt at
  that sample) and return `(e, w)`.
* `erle_db(echo, residual)` — `10·log10(Σ echo² / Σ residual²)`.
"""
import numpy as np


class NLMS:
    def __init__(self, taps, mu=0.5, eps=1e-6):
        self.w = np.zeros(taps)
        self.x_buf = np.zeros(taps)
        self.mu, self.eps = mu, eps

    def process(self, far, mic, adapt=True):
        self.x_buf[1:] = self.x_buf[:-1]
        self.x_buf[0] = far
        e = mic - self.w @ self.x_buf
        if adapt:
            self.w += self.mu * e * self.x_buf / (self.x_buf @ self.x_buf + self.eps)
        return e


def run(far, mic, taps, mu, freeze=None):
    f = NLMS(taps, mu)
    e = np.array([f.process(a, b, not (freeze is not None and freeze[i])) for i, (a, b) in enumerate(zip(far, mic))])
    return e, f.w


def erle_db(echo, residual):
    return float(10 * np.log10(np.sum(np.asarray(echo) ** 2) / (np.sum(np.asarray(residual) ** 2) + 1e-20)))
