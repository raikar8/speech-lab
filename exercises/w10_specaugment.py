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
    raise NotImplementedError  # TODO: implement


def time_mask(spec, T, rng, value=None, p=1.0):
    raise NotImplementedError  # TODO: implement


def spec_augment(spec, F=27, T=40, n_freq=2, n_time=2, seed=0, p=1.0):
    raise NotImplementedError  # TODO: implement
