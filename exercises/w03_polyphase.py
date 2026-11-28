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
    raise NotImplementedError  # TODO: implement


def polyphase_decimate(x, h, M):
    raise NotImplementedError  # TODO: implement


class StreamingDecimator:
    def __init__(self, h, M):
        raise NotImplementedError  # TODO: implement

    def process(self, block):
        raise NotImplementedError  # TODO: implement
