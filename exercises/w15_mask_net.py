"""
title: A causal GRU mask estimator that streams frame by frame (PyTorch)
week: 15
day: 4
level: hard
time: 60
tags: pytorch, enhancement, streaming, real-time
core: yes

Implement `class MaskNet(nn.Module)` with `__init__(self, n_bands=32, hidden=64, layers=2)`:

* `forward(feats, h=None)` — `feats` (batch, frames, n_bands) log band energies. Apply `nn.LayerNorm(n_bands)`, a
  **unidirectional** `nn.GRU(n_bands, hidden, layers, batch_first=True)`, then `nn.Linear(hidden, n_bands)` and a sigmoid.
  Return `(gains, h_new)` with gains in (0, 1), shape like feats.
* `step(frame, h=None)` — one frame `(batch, n_bands)` → `(gains (batch, n_bands), h_new)`, implemented by calling
  `forward` on a length-1 sequence. Streaming with `step` and carried `h` must equal `forward` on the whole sequence.
* `count_params(model)` — total trainable parameters.
* `macs_per_frame(n_bands, hidden, layers)` — multiply-accumulates per frame for the GRU + linear layers, counting
  each GRU layer as `3·(in·hidden + hidden·hidden)` where `in` is n_bands for layer 0 and hidden after, plus
  `hidden·n_bands` for the output layer (ignore biases, norms and nonlinearities).
* `si_sdr_loss(est, ref)` — negative mean SI-SDR over the batch for (batch, samples) tensors (zero-mean, projection,
  eps 1e-8).
"""

import torch

from torch import nn

class MaskNet(nn.Module):
    def __init__(self, n_bands=32, hidden=64, layers=2):
        raise NotImplementedError  # TODO: implement

    def forward(self, feats, h=None):
        raise NotImplementedError  # TODO: implement

    def step(self, frame, h=None):
        raise NotImplementedError  # TODO: implement


def count_params(model):
    raise NotImplementedError  # TODO: implement


def macs_per_frame(n_bands, hidden, layers):
    raise NotImplementedError  # TODO: implement


def si_sdr_loss(est, ref):
    raise NotImplementedError  # TODO: implement
