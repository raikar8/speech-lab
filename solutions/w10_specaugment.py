"""
title: SpecAugment (frequency and time masking)
week: 10
day: 4
level: easy
time: 25
tags: numpy, augmentation, training
core: no

* `freq_mask(spec, F, rng, value=None)` — `spec` is (bands, frames). Draw `f ~ U{0..F}` and `f0 ~ U{0..bands−f}`
  with `rng.integers` (inclusive upper bounds: use `rng.integers(0, F + 1)` then `rng.integers(0, bands − f + 1)`),
  set rows `f0 : f0+f` to `value` (default: the mean of spec). Return a new array; don't modify the input.
* `time_mask(spec, T, rng, value=None, p=1.0)` — same along frames, with the width additionally capped at
  `int(p · frames)`.
* `spec_augment(spec, F=27, T=40, n_freq=2, n_time=2, seed=0, p=1.0)` — apply `n_freq` frequency masks then `n_time`
  time masks with one `np.random.default_rng(seed)`, using the **original** spectrogram's mean as the value.
"""
import numpy as np


def freq_mask(spec, F, rng, value=None):
    out = np.array(spec, float, copy=True)
    v = out.mean() if value is None else value
    f = int(rng.integers(0, F + 1))
    f0 = int(rng.integers(0, out.shape[0] - f + 1))
    out[f0:f0 + f] = v
    return out


def time_mask(spec, T, rng, value=None, p=1.0):
    out = np.array(spec, float, copy=True)
    v = out.mean() if value is None else value
    t = int(rng.integers(0, min(T, int(p * out.shape[1])) + 1))
    t0 = int(rng.integers(0, out.shape[1] - t + 1))
    out[:, t0:t0 + t] = v
    return out


def spec_augment(spec, F=27, T=40, n_freq=2, n_time=2, seed=0, p=1.0):
    rng = np.random.default_rng(seed)
    v = float(np.mean(spec))
    out = np.array(spec, float, copy=True)
    for _ in range(n_freq):
        out = freq_mask(out, F, rng, v)
    for _ in range(n_time):
        out = time_mask(out, T, rng, v, p)
    return out
