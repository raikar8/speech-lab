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
    x = np.asarray(x)
    n = len(x)
    k = np.arange(n)
    W = np.exp(-2j * np.pi * np.outer(k, k) / n)
    return W @ x


def idft(X):
    X = np.asarray(X)
    n = len(X)
    k = np.arange(n)
    W = np.exp(2j * np.pi * np.outer(k, k) / n)
    return (W @ X) / n


def bin_frequencies(n, sr):
    return np.arange(n // 2 + 1) * sr / n


def peak_frequency(x, sr):
    X = np.abs(dft(x))[: len(x) // 2 + 1]
    X[0] = 0
    return float(bin_frequencies(len(x), sr)[int(np.argmax(X))])
