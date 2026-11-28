"""
title: Residual vector quantisation — train, encode, decode, bitrate
week: 21
day: 2
level: medium
time: 45
tags: numpy, codec, rvq, tokens
core: yes

* `nearest(X, C)` — index of the nearest codeword (squared Euclidean) in `C` (K, d) for every row of `X` (n, d).
* `kmeans(X, k, iters=20, seed=0)` — initialise with `k` distinct rows chosen by `np.random.default_rng(seed).choice`
  (without replacement), Lloyd iterations; empty clusters keep their previous centre. Return centres (k, d).
* `train_rvq(X, n_q, k, seed=0)` — codebook q is `kmeans(residual, k, seed=seed+q)` on the residual left by codebooks
  0..q−1. Return a list of n_q codebooks.
* `encode(X, books)` — codes (n_q, n) ints, stage by stage on residuals.
* `decode(codes, books)` — sum of the selected codewords; using only the first `len(codes)` books.
* `bitrate(frames_per_s, n_q, k)` — bits per second: `frames_per_s · n_q · log2(k)`.

Reconstruction error must not increase when more codebooks are used.
"""

import numpy as np

def nearest(X, C):
    raise NotImplementedError  # TODO: implement


def kmeans(X, k, iters=20, seed=0):
    raise NotImplementedError  # TODO: implement


def train_rvq(X, n_q, k, seed=0):
    raise NotImplementedError  # TODO: implement


def encode(X, books):
    raise NotImplementedError  # TODO: implement


def decode(codes, books):
    raise NotImplementedError  # TODO: implement


def bitrate(frames_per_s, n_q, k):
    raise NotImplementedError  # TODO: implement
