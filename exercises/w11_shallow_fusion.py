"""
title: Shallow fusion, n-best rescoring and contextual biasing
week: 11
day: 4
level: medium
time: 45
tags: python, decoding, language-model, biasing
core: yes

* `class BigramLM(sentences, alpha=0.1)` — word bigram LM with add-alpha smoothing. Vocabulary = all words in
  `sentences` plus `"</s>"` and `"<unk>"` (V = its size). `logprob(prev, word)` =
  `log((count(prev, word) + alpha) / (count(prev) + alpha·V))`, where each sentence starts with `prev = "<s>"`,
  `count(prev)` counts occurrences of prev as a *history*, and unknown words are mapped to `"<unk>"`.
  `score(words)` = sum over the sentence of `logprob` including the final `</s>`.
* `fused_score(am_logprob, words, lm, lm_weight, length_bonus)` —
  `am_logprob + lm_weight · lm.score(words) + length_bonus · len(words)`.
* `rescore(nbest, lm, lm_weight, length_bonus=0.0)` — `nbest` is a list of `(text, am_logprob)`; return it re-sorted by
  fused score (best first), as `(text, fused)` tuples.
* `bias_bonus(words, phrases, bonus)` — `bonus` × the number of words that are part of a complete occurrence of any
  bias phrase (phrases are strings of one or more words; occurrences may not overlap; scan left to right, longest
  phrase first).
"""

from collections import Counter

import numpy as np

class BigramLM:
    def __init__(self, sentences, alpha=0.1):
        raise NotImplementedError  # TODO: implement

    def _m(self, w):
        return w if w in self.vocab or w in ("<s>",) else "<unk>"

    def logprob(self, prev, word):
        raise NotImplementedError  # TODO: implement

    def score(self, words):
        raise NotImplementedError  # TODO: implement


def fused_score(am_logprob, words, lm, lm_weight, length_bonus):
    raise NotImplementedError  # TODO: implement


def rescore(nbest, lm, lm_weight, length_bonus=0.0):
    raise NotImplementedError  # TODO: implement


def bias_bonus(words, phrases, bonus):
    raise NotImplementedError  # TODO: implement
