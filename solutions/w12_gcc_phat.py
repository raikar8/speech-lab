"""
title: Time-difference of arrival with GCC-PHAT
week: 12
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
    n = 2 * max(len(x), len(y))
    X, Y = np.fft.rfft(x, n), np.fft.rfft(y, n)
    R = Y * np.conj(X)
    cc = np.fft.irfft(R / (np.abs(R) + 1e-12), n)
    max_lag = len(x) - 1 if max_lag is None else max_lag
    cc = np.r_[cc[-max_lag:], cc[:max_lag + 1]]
    return np.arange(-max_lag, max_lag + 1), cc


def tdoa(x, y, max_lag=None):
    lags, cc = gcc_phat(x, y, max_lag)
    return int(lags[np.argmax(cc)])


def angle_from_tdoa(lag, sr, d, c=343.0):
    return float(np.degrees(np.arccos(np.clip(c * lag / (sr * d), -1, 1))))
