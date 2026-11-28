"""
title: HMM forward algorithm and Viterbi decoding in log space
week: 6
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
    alpha = log_pi + log_B[0]
    for t in range(1, len(log_B)):
        alpha = _lse(alpha[:, None] + log_A, axis=0) + log_B[t]
    return float(_lse(alpha, axis=0))


def viterbi(log_pi, log_A, log_B):
    T, S = log_B.shape
    delta = log_pi + log_B[0]
    psi = np.zeros((T, S), int)
    for t in range(1, T):
        cand = delta[:, None] + log_A
        psi[t] = np.argmax(cand, axis=0)
        delta = cand[psi[t], np.arange(S)] + log_B[t]
    path = [int(np.argmax(delta))]
    for t in range(T - 1, 0, -1):
        path.append(int(psi[t, path[-1]]))
    return path[::-1], float(np.max(delta))


def left_to_right(n_states, stay):
    A = np.full((n_states, n_states), -np.inf)
    for i in range(n_states - 1):
        A[i, i] = np.log(stay)
        A[i, i + 1] = np.log(1 - stay)
    A[-1, -1] = 0.0
    return A
