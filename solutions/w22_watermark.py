"""
title: Spread-spectrum audio watermark — embed, detect, and measure robustness
week: 22
day: 4
level: medium
time: 45
tags: numpy, watermarking, security, deepfakes
core: yes

* `carrier(n, key)` — a ±1 pseudo-noise sequence of length n: `np.random.default_rng(key).choice([-1.0, 1.0], n)`.
* `embed(x, bits, key, alpha)` — split x into `len(bits)` equal segments of `n = len(x)//len(bits)` samples (any
  leftover samples are untouched). Add `alpha · (2·bit − 1) · c_seg` to segment i, where `c_seg` is the matching slice
  of `carrier(n·len(bits), key)`. Return a new array.
* `detect(y, n_bits, key)` — per segment, the normalised correlation
  `score_i = (y_seg · c_seg) / (‖y_seg‖·‖c_seg‖)`; bits are `score > 0`. Return `(bits, scores)` as arrays.
* `bit_error_rate(a, b)` — fraction of positions that differ.
* `snr_db(x, y)` — `10·log10(Σx² / Σ(y−x)²)`: how strong the watermark is relative to the host.
"""
import numpy as np


def carrier(n, key):
    return np.random.default_rng(key).choice([-1.0, 1.0], n)


def embed(x, bits, key, alpha):
    x = np.asarray(x, float)
    n = len(x) // len(bits)
    c = carrier(n * len(bits), key)
    y = x.copy()
    for i, b in enumerate(bits):
        y[i * n:(i + 1) * n] += alpha * (2 * b - 1) * c[i * n:(i + 1) * n]
    return y


def detect(y, n_bits, key):
    y = np.asarray(y, float)
    n = len(y) // n_bits
    c = carrier(n * n_bits, key)
    scores = np.array([(y[i * n:(i + 1) * n] @ c[i * n:(i + 1) * n]) /
                       (np.linalg.norm(y[i * n:(i + 1) * n]) * np.linalg.norm(c[i * n:(i + 1) * n]) + 1e-12)
                       for i in range(n_bits)])
    return (scores > 0).astype(int), scores


def bit_error_rate(a, b):
    return float(np.mean(np.asarray(a) != np.asarray(b)))


def snr_db(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(10 * np.log10(np.sum(x ** 2) / np.sum((y - x) ** 2)))
