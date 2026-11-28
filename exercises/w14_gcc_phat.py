"""
title: Time-difference of arrival with GCC-PHAT
week: 14
day: 3
level: medium
time: 35
tags: numpy, arrays, localisation
core: no

* `gcc_phat(x, y, max_lag=None)` — FFT both signals with `n = 2·max(len(x), len(y))` (zero-padded), cross-spectrum
  `R = Y·conj(X)`, PHAT weighting `R / (|R| + 1e-12)`, inverse rFFT. Return `(lags, cc)` where lags run from
  `−max_lag` to `+max_lag` (default `len(x) − 1`) and `cc[k]` is the correlation at that lag; a positive lag means `y`
  is a **delayed** copy of `x`.
* `tdoa(x, y, max_lag=None)` — the lag (samples) with the largest cc.
* `angle_from_tdoa(lag, sr, d, c=343.0)` — `degrees(arccos(clip(c·lag/(sr·d), −1, 1)))`.
"""

import numpy as np

def gcc_phat(x, y, max_lag=None):
    raise NotImplementedError  # TODO: implement


def tdoa(x, y, max_lag=None):
    raise NotImplementedError  # TODO: implement


def angle_from_tdoa(lag, sr, d, c=343.0):
    raise NotImplementedError  # TODO: implement
