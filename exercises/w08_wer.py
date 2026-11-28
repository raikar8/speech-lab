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
    raise NotImplementedError  # TODO: implement


def align(ref, hyp):
    raise NotImplementedError  # TODO: implement


def wer(ref, hyp):
    raise NotImplementedError  # TODO: implement


def cer(ref, hyp):
    raise NotImplementedError  # TODO: implement
