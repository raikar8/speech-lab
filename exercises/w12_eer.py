"""
title: Speaker verification scoring — cosine, EER and minDCF
week: 12
day: 2
level: medium
time: 35
tags: numpy, speaker, metrics
core: yes

* `cosine(a, b)` — cosine similarity between rows of `a` and `b` (same shapes (n, d) or (d,)); returns (n,) or scalar.
* `enroll(embeddings)` — mean of L2-normalised embeddings, then L2-normalised.
* `eer(target_scores, nontarget_scores)` — sweep thresholds over the sorted union of scores; at each threshold t,
  FRR = fraction of target scores < t, FAR = fraction of non-target scores ≥ t; return `(eer, threshold)` at the
  threshold minimising |FRR − FAR|, with eer = (FRR + FAR) / 2 there.
* `min_dcf(target_scores, nontarget_scores, p_target=0.01, c_miss=1, c_fa=1)` — minimum over the same thresholds of
  `c_miss·FRR·p_target + c_fa·FAR·(1 − p_target)`, divided by `min(c_miss·p_target, c_fa·(1 − p_target))`.
"""

import numpy as np

def cosine(a, b):
    raise NotImplementedError  # TODO: implement


def enroll(embeddings):
    raise NotImplementedError  # TODO: implement


def _rates(tgt, non):
    ths = np.sort(np.r_[tgt, non])
    frr = np.array([np.mean(tgt < t) for t in ths])
    far = np.array([np.mean(non >= t) for t in ths])
    return ths, frr, far

def eer(target_scores, nontarget_scores):
    raise NotImplementedError  # TODO: implement


def min_dcf(target_scores, nontarget_scores, p_target=0.01, c_miss=1, c_fa=1):
    raise NotImplementedError  # TODO: implement
