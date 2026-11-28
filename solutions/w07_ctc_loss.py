"""
title: CTC loss with the forward algorithm (log space)
week: 7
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
    ext = [blank]
    for l in labels:
        ext += [l, blank]
    return ext


def ctc_log_likelihood(log_probs, labels, blank=0):
    ext = extend(labels, blank)
    T, L = len(log_probs), len(ext)
    alpha = np.full((T, L), -np.inf)
    alpha[0, 0] = log_probs[0, blank]
    if L > 1:
        alpha[0, 1] = log_probs[0, ext[1]]
    for t in range(1, T):
        for s in range(L):
            terms = [alpha[t - 1, s]]
            if s > 0:
                terms.append(alpha[t - 1, s - 1])
            if s > 1 and ext[s] != blank and ext[s] != ext[s - 2]:
                terms.append(alpha[t - 1, s - 2])
            alpha[t, s] = _lse(terms) + log_probs[t, ext[s]] if _lse(terms) != -np.inf else -np.inf
    return float(_lse([alpha[-1, -1], alpha[-1, -2]] if L > 1 else [alpha[-1, -1]]))


def ctc_loss(log_probs, labels, blank=0):
    return -ctc_log_likelihood(log_probs, labels, blank)


def collapse(path, blank=0):
    out, prev = [], None
    for p in path:
        if p != prev and p != blank:
            out.append(p)
        prev = p
    return out
