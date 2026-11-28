"""
title: A causal GRU mask estimator that streams frame by frame (PyTorch)
week: 13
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
        super().__init__()
        self.norm = nn.LayerNorm(n_bands)
        self.gru = nn.GRU(n_bands, hidden, layers, batch_first=True)
        self.out = nn.Linear(hidden, n_bands)

    def forward(self, feats, h=None):
        y, h = self.gru(self.norm(feats), h)
        return torch.sigmoid(self.out(y)), h

    def step(self, frame, h=None):
        g, h = self.forward(frame[:, None, :], h)
        return g[:, 0], h


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def macs_per_frame(n_bands, hidden, layers):
    total = 0
    for i in range(layers):
        inp = n_bands if i == 0 else hidden
        total += 3 * (inp * hidden + hidden * hidden)
    return total + hidden * n_bands


def si_sdr_loss(est, ref):
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    alpha = (est * ref).sum(-1, keepdim=True) / ((ref * ref).sum(-1, keepdim=True) + 1e-8)
    t = alpha * ref
    sdr = 10 * torch.log10((t * t).sum(-1) / (((est - t) ** 2).sum(-1) + 1e-8) + 1e-8)
    return -sdr.mean()
