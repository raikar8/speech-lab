"""
title: Dynamic time warping for template matching
week: 8
day: 1
level: medium
time: 35
tags: numpy, dtw, dynamic-programming
core: yes

* `dtw(a, b)` — `a` (n, d), `b` (m, d). Local cost = Euclidean distance between frames. Accumulated cost
  `D[i, j] = C[i, j] + min(D[i−1, j], D[i, j−1], D[i−1, j−1])` with `D[0, 0] = C[0, 0]`. Return
  `(D[n−1, m−1], path)` where `path` is the list of `(i, j)` from `(0, 0)` to `(n−1, m−1)` obtained by backtracking
  (on ties prefer the diagonal, then `(i−1, j)`, then `(i, j−1)`).
* `classify(query, templates)` — `templates` is a dict `label -> (m, d) array`; return the label with the smallest DTW
  cost **normalised by (n + m)**.
"""

import numpy as np

def dtw(a, b):
    raise NotImplementedError  # TODO: implement


def classify(query, templates):
    raise NotImplementedError  # TODO: implement
