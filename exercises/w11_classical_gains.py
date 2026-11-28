"""
title: Classical suppression gains — spectral subtraction, Wiener, decision-directed SNR
week: 11
day: 3
level: medium
time: 45
tags: numpy, enhancement, wiener, real-time
core: yes

Arrays are per-frame vectors over frequency bins (or full (frames, bins) matrices where stated).

* `spectral_subtraction_gain(Y_pow, noise_pow, alpha=1.0, floor=0.0)` — `sqrt(max(1 − alpha·noise/Y, floor²))`
  (protect against Y_pow = 0 by adding 1e-12 to the denominator).
* `wiener_gain(xi, g_min=0.0)` — `max(xi / (1 + xi), g_min)`.
* `decision_directed(Y_pow, noise_pow, alpha=0.98, xi_min=10**(-25/10), g_min=0.0)` — process a `(frames, bins)` power
  spectrogram frame by frame (this is how a real-time suppressor runs): with `gamma = Y/noise`,
  `xi = max(alpha·A2_prev/noise + (1−alpha)·max(gamma − 1, 0), xi_min)`, gain `G = wiener_gain(xi, g_min)`, and
  `A2_prev = G²·Y` for the next frame (A2_prev starts at 0). Return `(xi, G)` matrices.
* `enhance_frame_stream(Y_frames, noise_pow, **kw)` — a generator version: yield `G` for one frame at a time from an
  iterable of `Y` power frames, carrying `A2_prev` between frames. It must produce exactly the same gains as
  `decision_directed`.
"""

import numpy as np

def spectral_subtraction_gain(Y_pow, noise_pow, alpha=1.0, floor=0.0):
    raise NotImplementedError  # TODO: implement


def wiener_gain(xi, g_min=0.0):
    raise NotImplementedError  # TODO: implement


def enhance_frame_stream(Y_frames, noise_pow, alpha=0.98, xi_min=10 ** (-25 / 10), g_min=0.0):
    raise NotImplementedError  # TODO: implement


def decision_directed(Y_pow, noise_pow, alpha=0.98, xi_min=10 ** (-25 / 10), g_min=0.0):
    raise NotImplementedError  # TODO: implement
