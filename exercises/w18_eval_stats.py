"""
title: Evaluation statistics — MOS confidence intervals and a paired bootstrap for WER
week: 18
day: 5
level: medium
time: 45
tags: numpy, evaluation, statistics, wer, mos
core: yes

* `mos_ci(ratings, conf=0.95)` — `(mean, half_width)` of the Student-t interval: `t_{(1+conf)/2, N−1} · s / √N` with
  the sample standard deviation (`ddof=1`). Use `scipy.stats.t.ppf`.
* `listener_mos_ci(table, conf=0.95)` — `table` is listeners × items for one condition (may contain NaN for missing
  ratings). Average each listener's ratings first (ignoring NaN), then apply `mos_ci` to the listener means.
* `corpus_wer(errors, words)` — Σ errors / Σ words over utterances (arrays of per-utterance counts).
* `bootstrap_wer_ci(errors, words, n_boot=2000, seed=0, conf=0.95)` — resample utterance indices with replacement
  (`np.random.default_rng(seed).integers(0, n, (n_boot, n))`), compute the corpus WER of each resample and return the
  `(lower, upper)` percentiles.
* `paired_bootstrap_delta(err_a, err_b, words, n_boot=5000, seed=0)` — on the **same** resampled utterances for both
  systems, compute `WER_b − WER_a`; return `(delta_full_set, lower_2.5, upper_97.5)`.
"""

import numpy as np

import scipy.stats as stats

def mos_ci(ratings, conf=0.95):
    raise NotImplementedError  # TODO: implement


def listener_mos_ci(table, conf=0.95):
    raise NotImplementedError  # TODO: implement


def corpus_wer(errors, words):
    raise NotImplementedError  # TODO: implement


def bootstrap_wer_ci(errors, words, n_boot=2000, seed=0, conf=0.95):
    raise NotImplementedError  # TODO: implement


def paired_bootstrap_delta(err_a, err_b, words, n_boot=5000, seed=0):
    raise NotImplementedError  # TODO: implement
