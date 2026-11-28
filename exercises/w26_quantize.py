"""
title: int8 quantisation — per-tensor vs per-channel, and an int8 linear layer
week: 26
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
    raise NotImplementedError  # TODO: implement


def scale_per_channel(W):
    raise NotImplementedError  # TODO: implement


def quantize(W, s):
    raise NotImplementedError  # TODO: implement


def dequantize(q, s):
    raise NotImplementedError  # TODO: implement


def weight_snr_db(W, Wq):
    raise NotImplementedError  # TODO: implement


def int8_linear(x, W, b=None):
    raise NotImplementedError  # TODO: implement
