"""
title: Classical suppression gains — spectral subtraction, Wiener, decision-directed SNR
week: 13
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
    return np.sqrt(np.maximum(1 - alpha * noise_pow / (Y_pow + 1e-12), floor ** 2))


def wiener_gain(xi, g_min=0.0):
    return np.maximum(xi / (1 + xi), g_min)


def enhance_frame_stream(Y_frames, noise_pow, alpha=0.98, xi_min=10 ** (-25 / 10), g_min=0.0):
    A2 = None
    for Y in Y_frames:
        Y = np.asarray(Y, float)
        if A2 is None:
            A2 = np.zeros_like(Y)
        gamma = Y / noise_pow
        xi = np.maximum(alpha * A2 / noise_pow + (1 - alpha) * np.maximum(gamma - 1, 0), xi_min)
        G = wiener_gain(xi, g_min)
        A2 = G ** 2 * Y
        yield xi, G


def decision_directed(Y_pow, noise_pow, alpha=0.98, xi_min=10 ** (-25 / 10), g_min=0.0):
    out = list(enhance_frame_stream(Y_pow, noise_pow, alpha, xi_min, g_min))
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])
