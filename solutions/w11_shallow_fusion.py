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
        self.alpha = alpha
        self.big, self.hist = Counter(), Counter()
        vocab = {"</s>", "<unk>"}
        for s in sentences:
            w = s.split()
            vocab.update(w)
            for a, b in zip(["<s>"] + w, w + ["</s>"]):
                self.big[(a, b)] += 1
                self.hist[a] += 1
        self.vocab = vocab

    def _m(self, w):
        return w if w in self.vocab or w in ("<s>",) else "<unk>"

    def logprob(self, prev, word):
        prev, word = self._m(prev), self._m(word)
        V = len(self.vocab)
        return float(np.log((self.big[(prev, word)] + self.alpha) / (self.hist[prev] + self.alpha * V)))

    def score(self, words):
        return sum(self.logprob(a, b) for a, b in zip(["<s>"] + list(words), list(words) + ["</s>"]))


def fused_score(am_logprob, words, lm, lm_weight, length_bonus):
    return am_logprob + lm_weight * lm.score(words) + length_bonus * len(words)


def rescore(nbest, lm, lm_weight, length_bonus=0.0):
    out = [(t, fused_score(a, t.split(), lm, lm_weight, length_bonus)) for t, a in nbest]
    return sorted(out, key=lambda x: -x[1])


def bias_bonus(words, phrases, bonus):
    ph = sorted((p.split() for p in phrases), key=len, reverse=True)
    i, hit = 0, 0
    while i < len(words):
        for p in ph:
            if words[i:i + len(p)] == p:
                hit += len(p)
                i += len(p)
                break
        else:
            i += 1
    return bonus * hit
