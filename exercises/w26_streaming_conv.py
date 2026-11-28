"""
title: Causal convolution with a streaming cache (PyTorch) — the core of streaming encoders
week: 26
day: 1
level: hard
time: 50
tags: pytorch, streaming, real-time, convolution
core: yes

Implement `class CausalConv1d(nn.Module)` with `__init__(self, channels_in, channels_out, kernel, dilation=1)`:

* It wraps `nn.Conv1d(channels_in, channels_out, kernel, dilation=dilation)` with **no** padding.
* `receptive = (kernel − 1)·dilation` — the left context the layer needs.
* `forward(x)` — offline causal convolution of `x` (batch, channels, T): left-pad with `receptive` zeros, then conv.
  Output (batch, channels_out, T).
* `stream(chunk, cache=None)` — streaming: `chunk` (batch, channels, n). `cache` holds the last `receptive` input
  frames (zeros if None). Concatenate cache + chunk, convolve, return `(output (batch, out, n), new_cache)` where
  new_cache is the last `receptive` frames of the concatenation. Feeding a sequence chunk by chunk (any chunk sizes)
  must equal `forward` on the whole sequence.
* `lookahead_frames(kernel, dilation, causal)` — 0 if causal, else `(kernel − 1)·dilation // 2` (a centred conv).
"""

import torch

import torch.nn.functional as F

from torch import nn

class CausalConv1d(nn.Module):
    def __init__(self, channels_in, channels_out, kernel, dilation=1):
        raise NotImplementedError  # TODO: implement

    def forward(self, x):
        raise NotImplementedError  # TODO: implement

    def stream(self, chunk, cache=None):
        raise NotImplementedError  # TODO: implement


def lookahead_frames(kernel, dilation, causal):
    raise NotImplementedError  # TODO: implement
