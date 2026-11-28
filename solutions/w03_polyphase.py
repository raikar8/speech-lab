"""
title: Polyphase decimator — resample 48 kHz to 16 kHz at a third of the cost
week: 3
day: 3
level: medium
time: 45
tags: numpy, multirate, resampling, real-time
core: yes

* `decimate_reference(x, h, M)` — the obvious way: `np.convolve(x, h)[:len(x)]`, then keep samples `0, M, 2M, …`.
* `polyphase_decimate(x, h, M)` — the same output computed with `M` sub-filters `h_p = h[p::M]` running at the low
  rate: `y[m] = Σ_p Σ_k h_p[k] · x[(m−k)·M − p]` (input samples with negative index are zero). Output length
  `ceil(len(x)/M)`. Must match `decimate_reference` to 1e-10.
* `class StreamingDecimator(h, M)` with `process(block) -> np.ndarray` — real-time version: blocks of any length
  (not necessarily multiples of M) arrive one after another; keep the filter history and the phase between calls so
  the concatenated outputs equal `decimate_reference` on the concatenated input.
"""
import numpy as np


def decimate_reference(x, h, M):
    return np.convolve(np.asarray(x, float), h)[:len(x)][::M]


def polyphase_decimate(x, h, M):
    x = np.asarray(x, float)
    n_out = (len(x) + M - 1) // M
    y = np.zeros(n_out)
    for p in range(M):
        hp = h[p::M]
        if len(hp) == 0:
            continue
        idx = np.arange(n_out) * M - p
        xp = np.where(idx >= 0, x[np.clip(idx, 0, len(x) - 1)], 0.0)
        y += np.convolve(xp, hp)[:n_out]
    return y


class StreamingDecimator:
    def __init__(self, h, M):
        self.h = np.asarray(h, float)
        self.M = M
        self.hist = np.zeros(len(h) - 1)
        self.phase = 0          # index (within the stream) of the next sample to output, modulo bookkeeping

    def process(self, block):
        block = np.asarray(block, float)
        buf = np.r_[self.hist, block]
        L = len(self.h)
        out = []
        # output positions inside this block: n = phase, phase+M, ...
        n = self.phase
        while n < len(block):
            seg = buf[n:n + L][::-1]        # x[n_abs], x[n_abs-1], ..., x[n_abs-L+1]
            out.append(seg @ self.h)
            n += self.M
        self.phase = n - len(block)
        self.hist = buf[len(buf) - (L - 1):] if L > 1 else np.zeros(0)
        return np.array(out)
