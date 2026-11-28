"""
title: Metrics beyond WER — slot F1, task success and Average Lagging
week: 22
day: 2
level: easy
time: 30
tags: python, slu, speech-translation, evaluation
core: no

* `slot_f1(ref_slots, hyp_slots)` — lists (one per utterance) of dicts `{slot_name: value}`. A predicted slot is a
  true positive only if the reference has the same name **and** value. Micro-averaged over the corpus:
  precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R) (0 when P+R = 0).
* `task_success(ref_intents, hyp_intents, ref_slots, hyp_slots)` — fraction of utterances with the right intent **and**
  exactly the reference slot dict.
* `wait_k_delays(n_src, n_tgt, k)` — for each target word i = 1…n_tgt, the number of source words read before writing
  it: `min(k + i − 1, n_src)`. Return a NumPy int array.
* `average_lagging(delays, n_src, n_tgt)` — with γ = n_tgt/n_src and τ = the first (1-based) target index whose
  delay equals n_src (or n_tgt if none does): `AL = (1/τ) · Σ_{i=1..τ} [delays_i − (i−1)/γ]`.
"""

import numpy as np

def slot_f1(ref_slots, hyp_slots):
    raise NotImplementedError  # TODO: implement


def task_success(ref_intents, hyp_intents, ref_slots, hyp_slots):
    raise NotImplementedError  # TODO: implement


def wait_k_delays(n_src, n_tgt, k):
    raise NotImplementedError  # TODO: implement


def average_lagging(delays, n_src, n_tgt):
    raise NotImplementedError  # TODO: implement
