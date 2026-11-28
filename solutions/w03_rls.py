"""
title: Adaptive filters — NLMS and RLS system identification
week: 3
day: 5
level: medium
time: 50
tags: numpy, adaptive-filter, nlms, rls, aec
core: yes

Identify an unknown FIR `h` (length L) from input `x` and desired signal `d = h * x + noise`, sample by sample.
The regressor at time n is `u_n = [x[n], x[n−1], …, x[n−L+1]]` (zeros before the start). Error `e[n] = d[n] − w·u_n`
is computed **before** the update.

* `nlms(x, d, L, mu=0.5, eps=1e-6)` — `w ← w + mu·e·u / (eps + u·u)`. Return `(w, e)`.
* `rls(x, d, L, lam=0.999, delta=0.01)` — with `P = I/delta` initially: `k = P u / (lam + uᵀ P u)`, `w ← w + k e`,
  `P ← (P − k uᵀ P)/lam`. Return `(w, e)`.
* `misalignment_db(h, w)` — `10·log10(‖h − w‖² / ‖h‖²)`.
"""
import numpy as np


def _regressors(x, L):
    x = np.asarray(x, float)
    buf = np.zeros(L)
    for xn in x:
        buf = np.r_[xn, buf[:-1]]
        yield buf


def nlms(x, d, L, mu=0.5, eps=1e-6):
    w = np.zeros(L)
    e = np.zeros(len(x))
    for n, u in enumerate(_regressors(x, L)):
        e[n] = d[n] - w @ u
        w = w + mu * e[n] * u / (eps + u @ u)
    return w, e


def rls(x, d, L, lam=0.999, delta=0.01):
    w = np.zeros(L)
    P = np.eye(L) / delta
    e = np.zeros(len(x))
    for n, u in enumerate(_regressors(x, L)):
        e[n] = d[n] - w @ u
        Pu = P @ u
        k = Pu / (lam + u @ Pu)
        w = w + k * e[n]
        P = (P - np.outer(k, Pu)) / lam
    return w, e


def misalignment_db(h, w):
    h, w = np.asarray(h, float), np.asarray(w, float)
    return 10 * np.log10(np.sum((h - w) ** 2) / np.sum(h ** 2))
