"""
title: HMM forward algorithm and Viterbi decoding in log space
week: 8
day: 3
level: medium
time: 45
tags: numpy, hmm, viterbi, probability
core: yes

All inputs are log-probabilities: `log_pi` (S,), `log_A` (S, S) with `A[i, j] = P(next=j | current=i)`, and
`log_B` (T, S) emission log-likelihoods per frame.

* `forward(log_pi, log_A, log_B)` — return `log p(observations)` (sum over all state paths), computed with the forward
  recursion and log-sum-exp (no underflow for T = 1000).
* `viterbi(log_pi, log_A, log_B)` — return `(path, best_log_prob)` with `path` a list of T state indices.
* `left_to_right(n_states, stay)` — log transition matrix of a left-to-right HMM: each state stays with probability
  `stay` and moves to the next with `1 − stay`; the last state stays with probability 1 (use `-np.inf` for impossible
  transitions).
"""

import numpy as np

def _lse(a, axis=0):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m, axis=axis)

def forward(log_pi, log_A, log_B):
    raise NotImplementedError  # TODO: implement


def viterbi(log_pi, log_A, log_B):
    raise NotImplementedError  # TODO: implement


def left_to_right(n_states, stay):
    raise NotImplementedError  # TODO: implement
