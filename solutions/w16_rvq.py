"""
title: Residual vector quantisation — train, encode, decode, bitrate
week: 16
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
    return np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)


def kmeans(X, k, iters=20, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].astype(float).copy()
    for _ in range(iters):
        a = nearest(X, C)
        for j in range(k):
            if np.any(a == j):
                C[j] = X[a == j].mean(0)
    return C


def train_rvq(X, n_q, k, seed=0):
    R, books = np.asarray(X, float).copy(), []
    for q in range(n_q):
        C = kmeans(R, k, seed=seed + q)
        R = R - C[nearest(R, C)]
        books.append(C)
    return books


def encode(X, books):
    R, codes = np.asarray(X, float).copy(), []
    for C in books:
        idx = nearest(R, C)
        R = R - C[idx]
        codes.append(idx)
    return np.array(codes)


def decode(codes, books):
    return sum(books[q][codes[q]] for q in range(len(codes)))


def bitrate(frames_per_s, n_q, k):
    return frames_per_s * n_q * np.log2(k)
