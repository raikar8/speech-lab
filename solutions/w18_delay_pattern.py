"""
title: Codebook delay pattern for multi-codebook speech-token generation
week: 18
day: 1
level: medium
time: 30
tags: numpy, audio-llm, tokens, codec
core: yes

`codes` is an int array (Q, T): Q codebooks for T frames.

* `apply_delay(codes, pad)` — shift codebook q right by q steps: output (Q, T + Q − 1) filled with `pad`, where
  `out[q, t + q] = codes[q, t]`.
* `undo_delay(delayed, Q)` — invert `apply_delay` (return (Q, T) with T = delayed.shape[1] − Q + 1).
* `flatten(codes)` — interleave frame by frame: `[c[0,0], c[1,0], …, c[Q−1,0], c[0,1], …]` (1-D, length Q·T).
* `steps_needed(Q, T, pattern)` — generation steps for `pattern` in {"flatten", "parallel", "delay"}: Q·T, T, T + Q − 1.
"""
import numpy as np


def apply_delay(codes, pad):
    Q, T = codes.shape
    out = np.full((Q, T + Q - 1), pad, dtype=codes.dtype)
    for q in range(Q):
        out[q, q:q + T] = codes[q]
    return out


def undo_delay(delayed, Q):
    T = delayed.shape[1] - Q + 1
    return np.stack([delayed[q, q:q + T] for q in range(Q)])


def flatten(codes):
    return np.asarray(codes).T.reshape(-1)


def steps_needed(Q, T, pattern):
    return {"flatten": Q * T, "parallel": T, "delay": T + Q - 1}[pattern]
