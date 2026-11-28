"""
title: Length regulator and monotonic alignment search (FastSpeech / Glow-TTS)
week: 20
day: 4
level: medium
time: 45
tags: numpy, tts, alignment, dynamic-programming
core: yes

* `length_regulate(h, durations)` — `h` (tokens, dim), integer durations (tokens,): repeat row i `durations[i]` times
  (`np.repeat`). Durations may be 0 (token skipped).
* `scale_durations(durations, alpha)` — speaking-rate control: `max(1, round(d / alpha))` for d > 0, keep 0 as 0.
* `mas(log_lik)` — monotonic alignment search over a `(tokens, frames)` log-likelihood matrix (tokens ≤ frames): find
  the path that starts at (0, 0), ends at (tokens−1, frames−1), and at every frame either stays on the same token or
  moves to the next one, maximising the summed log-likelihood. Q[i, j] = L[i, j] + max(Q[i, j−1], Q[i−1, j−1]).
  Return the token index for every frame (frames,). On ties when backtracking, prefer moving to the previous token.
* `durations_from_alignment(alignment, n_tokens)` — frames per token (`np.bincount`).
"""
import numpy as np


def length_regulate(h, durations):
    return np.repeat(np.asarray(h), np.asarray(durations, int), axis=0)


def scale_durations(durations, alpha):
    d = np.asarray(durations, float)
    return np.where(d > 0, np.maximum(1, np.round(d / alpha)), 0).astype(int)


def mas(log_lik):
    L = np.asarray(log_lik, float)
    n, T = L.shape
    Q = np.full((n, T), -np.inf)
    Q[0, 0] = L[0, 0]
    for j in range(1, T):
        for i in range(min(n, j + 1)):
            prev = max(Q[i, j - 1], Q[i - 1, j - 1] if i > 0 else -np.inf)
            Q[i, j] = L[i, j] + prev
    path = np.zeros(T, int)
    i = n - 1
    for j in range(T - 1, -1, -1):
        path[j] = i
        if j > 0 and i > 0 and Q[i - 1, j - 1] >= Q[i, j - 1]:
            i -= 1
    return path


def durations_from_alignment(alignment, n_tokens):
    return np.bincount(alignment, minlength=n_tokens)
