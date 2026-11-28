"""
title: int8 quantisation — per-tensor vs per-channel, and an int8 linear layer
week: 20
day: 2
level: medium
time: 45
tags: numpy, quantisation, embedded, optimisation
core: yes

Symmetric quantisation to int8 range [−127, 127] (we skip −128 for symmetry).

* `scale_per_tensor(W)` — `max|W| / 127` (scalar); `scale_per_channel(W)` — `max|W[i, :]| / 127` per output row,
  shape (out, 1). Use 1e-12 as the minimum scale.
* `quantize(W, s)` — `clip(round(W / s), −127, 127)` as int8 (NumPy int8 dtype). `dequantize(q, s)` — `q·s` (float).
* `weight_snr_db(W, Wq)` — `10·log10(ΣW² / Σ(W − Wq)²)`.
* `int8_linear(x, W, b=None)` — simulate an int8 layer: activations quantised per tensor (`s_x = max|x|/127`), weights
  per channel; integer matmul accumulated in int32 (`x_q.astype(int32) @ W_q.T.astype(int32)`), then dequantise with
  `s_x · s_w.T` and add the float bias. Return float output (n, out).
"""
import numpy as np


def scale_per_tensor(W):
    return max(float(np.max(np.abs(W))) / 127, 1e-12)


def scale_per_channel(W):
    return np.maximum(np.max(np.abs(W), axis=1, keepdims=True) / 127, 1e-12)


def quantize(W, s):
    return np.clip(np.round(np.asarray(W) / s), -127, 127).astype(np.int8)


def dequantize(q, s):
    return q.astype(float) * s


def weight_snr_db(W, Wq):
    return float(10 * np.log10(np.sum(W ** 2) / (np.sum((W - Wq) ** 2) + 1e-30)))


def int8_linear(x, W, b=None):
    sx = scale_per_tensor(x)
    sw = scale_per_channel(W)
    xq, wq = quantize(x, sx), quantize(W, sw)
    acc = xq.astype(np.int32) @ wq.T.astype(np.int32)
    y = acc.astype(float) * sx * sw.T
    return y + (0 if b is None else b)
