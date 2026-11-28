"""
title: Word error rate with an alignment you can print
week: 8
day: 5
level: easy
time: 30
tags: python, wer, dynamic-programming, evaluation
core: yes

* `normalize(text)` — lowercase, replace any character that is not a letter, digit, apostrophe or space by a space,
  collapse whitespace, strip.
* `align(ref, hyp)` — `ref`, `hyp` lists of words. Minimum-edit (Levenshtein) alignment with unit costs. Return
  `(S, D, I, ops)` where ops is a list of `(op, ref_word, hyp_word)` with op in `"=", "S", "D", "I"` (use `""` for the
  missing side). When several alignments are optimal, prefer match/substitution, then deletion, then insertion while
  backtracking from the end.
* `wer(ref, hyp)` — normalise both strings, align on words, return `(S + D + I) / max(1, N)`.
* `cer(ref, hyp)` — the same on characters of the normalised strings with spaces removed.
"""
import re

import numpy as np


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", text.lower())).strip()


def align(ref, hyp):
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), D[i - 1, j] + 1, D[i, j - 1] + 1)
    i, j, ops = n, m, []
    s = d = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            op = "=" if ref[i - 1] == hyp[j - 1] else "S"
            s += op == "S"
            ops.append((op, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            d += 1
            ops.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            ins += 1
            ops.append(("I", "", hyp[j - 1]))
            j -= 1
    return s, d, ins, ops[::-1]


def wer(ref, hyp):
    r, h = normalize(ref).split(), normalize(hyp).split()
    s, d, i, _ = align(r, h)
    return (s + d + i) / max(1, len(r))


def cer(ref, hyp):
    r, h = list(normalize(ref).replace(" ", "")), list(normalize(hyp).replace(" ", ""))
    s, d, i, _ = align(r, h)
    return (s + d + i) / max(1, len(r))
