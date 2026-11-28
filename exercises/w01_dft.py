"""
title: The DFT from scratch (and checking it against the FFT)
week: 1
day: 5
level: easy
time: 30
tags: numpy, dft, basics
core: yes

Implement, with NumPy but **without** `np.fft`:

* `dft(x)` — complex DFT of a real or complex 1-D array: `X[k] = Σ_n x[n]·exp(−j2πkn/N)`. Vectorise it with an N×N
  matrix (O(N²) is fine).
* `idft(X)` — the inverse, `x[n] = (1/N) Σ_k X[k]·exp(+j2πkn/N)`.
* `bin_frequencies(n, sr)` — the frequency in Hz of each of the `n//2 + 1` non-negative bins of an n-point real DFT.
* `peak_frequency(x, sr)` — frequency (Hz) of the largest-magnitude non-DC bin among the non-negative bins of `dft(x)`.
"""

import numpy as np

def dft(x):
    raise NotImplementedError  # TODO: implement


def idft(X):
    raise NotImplementedError  # TODO: implement


def bin_frequencies(n, sr):
    raise NotImplementedError  # TODO: implement


def peak_frequency(x, sr):
    raise NotImplementedError  # TODO: implement
