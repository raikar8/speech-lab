"""
title: Noise PSD tracking with minimum statistics (streaming)
week: 11
day: 4
level: medium
time: 40
tags: numpy, enhancement, noise-estimation, streaming
core: no

Implement `class MinStatsTracker(n_bins, smooth=0.85, window=100, bias=1.5)`:

* `update(p)` — `p` is one frame's power spectrum (n_bins,). Smooth recursively per bin:
  `S = smooth·S + (1 − smooth)·p` (initialise S with the first frame). Keep the last `window` values of S in a ring
  buffer (fixed-size array, no growing lists) and return the noise estimate `bias · min(S over the buffer)` per bin.
  Before the buffer is full, take the min over the frames seen so far.
* `track(P, **kw)` — run a tracker over a `(frames, bins)` matrix and return all estimates as a `(frames, bins)` array.
"""

import numpy as np

class MinStatsTracker:
    def __init__(self, n_bins, smooth=0.85, window=100, bias=1.5):
        raise NotImplementedError  # TODO: implement

    def update(self, p):
        raise NotImplementedError  # TODO: implement


def track(P, **kw):
    raise NotImplementedError  # TODO: implement
