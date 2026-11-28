"""
title: Permutation-invariant training loss (brute force and Hungarian)
week: 16
day: 1
level: medium
time: 35
tags: numpy, separation, pit
core: yes

`est` and `ref` are arrays of shape (C, samples): C estimated and C reference sources.

* `neg_si_sdr(ref, est)` — negative SI-SDR of one pair (zero-mean, projection; eps 1e-20).
* `pairwise_loss(est, ref, loss=neg_si_sdr)` — (C, C) matrix `L[i, j] = loss(ref[i], est[j])`.
* `pit_bruteforce(est, ref)` — minimum over all permutations π of the **mean** of `L[i, π(i)]`; return
  `(loss, perm)` with perm a tuple where `perm[i]` is the estimate index assigned to reference i.
* `pit_hungarian(est, ref)` — the same result using `scipy.optimize.linear_sum_assignment` on the matrix (polynomial
  instead of C!).
* `reorder(est, perm)` — the estimates reordered to match the references.
"""
import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment


def neg_si_sdr(ref, est):
    r, e = ref - ref.mean(), est - est.mean()
    t = np.dot(e, r) / (np.dot(r, r) + 1e-20) * r
    return -float(10 * np.log10(np.sum(t ** 2) / (np.sum((e - t) ** 2) + 1e-20) + 1e-20))


def pairwise_loss(est, ref, loss=neg_si_sdr):
    C = len(ref)
    return np.array([[loss(ref[i], est[j]) for j in range(C)] for i in range(C)])


def pit_bruteforce(est, ref):
    L = pairwise_loss(est, ref)
    best = min(itertools.permutations(range(len(ref))), key=lambda p: np.mean([L[i, p[i]] for i in range(len(p))]))
    return float(np.mean([L[i, best[i]] for i in range(len(best))])), tuple(best)


def pit_hungarian(est, ref):
    L = pairwise_loss(est, ref)
    r, c = linear_sum_assignment(L)
    perm = tuple(int(x) for x in c[np.argsort(r)])
    return float(L[np.arange(len(perm)), list(perm)].mean()), perm


def reorder(est, perm):
    return np.asarray(est)[list(perm)]
