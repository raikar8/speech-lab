"""
title: Speaker verification scoring — cosine, EER and minDCF
week: 10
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
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.sum(a * b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def enroll(embeddings):
    e = np.asarray(embeddings, float)
    e = e / np.linalg.norm(e, axis=-1, keepdims=True)
    m = e.mean(0)
    return m / np.linalg.norm(m)


def _rates(tgt, non):
    ths = np.sort(np.r_[tgt, non])
    frr = np.array([np.mean(tgt < t) for t in ths])
    far = np.array([np.mean(non >= t) for t in ths])
    return ths, frr, far


def eer(target_scores, nontarget_scores):
    ths, frr, far = _rates(np.asarray(target_scores), np.asarray(nontarget_scores))
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2), float(ths[i])


def min_dcf(target_scores, nontarget_scores, p_target=0.01, c_miss=1, c_fa=1):
    _, frr, far = _rates(np.asarray(target_scores), np.asarray(nontarget_scores))
    dcf = c_miss * frr * p_target + c_fa * far * (1 - p_target)
    return float(dcf.min() / min(c_miss * p_target, c_fa * (1 - p_target)))
