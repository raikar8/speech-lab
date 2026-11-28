"""
title: Streaming encoder arithmetic — subsampling, chunked attention masks and latency
week: 10
day: 5
level: medium
time: 35
tags: numpy, streaming, attention, latency
core: yes

* `conv_out_len(n, kernel, stride, padding=0)` — output length of a 1-D convolution: `(n + 2p − k) // s + 1`.
* `subsampled_len(n, layers)` — apply `conv_out_len` for each `(kernel, stride, padding)` in `layers`.
* `chunk_mask(T, chunk, left_chunks=None)` — boolean (T, T) mask, `True` = query i may attend to key j: allowed iff
  `j // chunk <= i // chunk` and, if `left_chunks` is not None, `j // chunk >= i // chunk − left_chunks`.
* `causal_mask(T)` — the special case `chunk = 1`.
* `algorithmic_latency_ms(chunk, frame_ms, right_context=0)` — average wait of a frame before its chunk (plus right
  context) is complete: `((chunk − 1) / 2 + right_context) · frame_ms`.
* `max_lookahead_ms(chunk, frame_ms, right_context=0)` — the worst case: `(chunk − 1 + right_context) · frame_ms`.
"""

import numpy as np

def conv_out_len(n, kernel, stride, padding=0):
    raise NotImplementedError  # TODO: implement


def subsampled_len(n, layers):
    raise NotImplementedError  # TODO: implement


def chunk_mask(T, chunk, left_chunks=None):
    raise NotImplementedError  # TODO: implement


def causal_mask(T):
    raise NotImplementedError  # TODO: implement


def algorithmic_latency_ms(chunk, frame_ms, right_context=0):
    raise NotImplementedError  # TODO: implement


def max_lookahead_ms(chunk, frame_ms, right_context=0):
    raise NotImplementedError  # TODO: implement
