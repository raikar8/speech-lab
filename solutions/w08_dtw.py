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
    a, b = np.asarray(a, float), np.asarray(b, float)
    n, m = len(a), len(b)
    C = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    D = np.full((n, m), np.inf)
    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0:
                D[i, j] = C[0, 0]
                continue
            best = min(D[i - 1, j] if i else np.inf, D[i, j - 1] if j else np.inf,
                       D[i - 1, j - 1] if i and j else np.inf)
            D[i, j] = C[i, j] + best
    i, j, path = n - 1, m - 1, [(n - 1, m - 1)]
    while (i, j) != (0, 0):
        cands = []
        if i and j:
            cands.append((D[i - 1, j - 1], 0, (i - 1, j - 1)))
        if i:
            cands.append((D[i - 1, j], 1, (i - 1, j)))
        if j:
            cands.append((D[i, j - 1], 2, (i, j - 1)))
        i, j = min(cands)[2]
        path.append((i, j))
    return float(D[-1, -1]), path[::-1]


def classify(query, templates):
    return min(templates, key=lambda k: dtw(query, templates[k])[0] / (len(query) + len(templates[k])))
