"""
title: CTC loss with the forward algorithm (log space)
week: 9
day: 2
level: hard
time: 60
tags: numpy, ctc, asr, dynamic-programming
core: yes

`log_probs` is a `(T, V)` array of per-frame log-softmax outputs; `labels` a list of ints (no blanks); blank index 0.

* `extend(labels, blank=0)` — the blank-interleaved sequence `[b, l1, b, l2, …, lU, b]` (length 2U+1).
* `ctc_log_likelihood(log_probs, labels, blank=0)` — `log p(labels | x)` by the CTC forward recursion: from state s you
  may come from s, s−1, and s−2 (only if `ext[s]` is not blank and `ext[s] != ext[s−2]`); initialise with the first
  blank and the first label; the result is log-sum-exp of the last two states at T−1. Return −inf if `T` is too short.
* `ctc_loss(log_probs, labels, blank=0)` — negative of the above.
* `collapse(path, blank=0)` — merge repeats, then remove blanks.

Your loss must equal `torch.nn.functional.ctc_loss(..., reduction="sum")` (tests compare) and the brute-force sum
over all paths for tiny cases.
"""

import numpy as np

def _lse(xs):
    xs = [x for x in xs if x != -np.inf]
    if not xs:
        return -np.inf
    m = max(xs)
    return m + np.log(sum(np.exp(x - m) for x in xs))

def extend(labels, blank=0):
    raise NotImplementedError  # TODO: implement


def ctc_log_likelihood(log_probs, labels, blank=0):
    raise NotImplementedError  # TODO: implement


def ctc_loss(log_probs, labels, blank=0):
    raise NotImplementedError  # TODO: implement


def collapse(path, blank=0):
    raise NotImplementedError  # TODO: implement
