import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))
CORPUS = ["turn on the kitchen lights", "turn off the lights", "the kitchen is warm"]


def test_bigram_probabilities():
    lm = m.BigramLM(CORPUS, alpha=0.1)
    V = len(lm.vocab)
    assert abs(lm.logprob("<s>", "turn") - np.log((2 + 0.1) / (3 + 0.1 * V))) < 1e-12
    assert lm.logprob("the", "kitchen") > lm.logprob("the", "kitten")
    total = sum(np.exp(lm.logprob("the", w)) for w in lm.vocab)
    assert abs(total - 1) < 1e-9


def test_rescoring_fixes_acoustic_confusion():
    lm = m.BigramLM(CORPUS)
    nbest = [("turn on the kitten lights", -10.0), ("turn on the kitchen lights", -10.5)]
    assert m.rescore(nbest, lm, 0.0)[0][0] == "turn on the kitten lights"
    assert m.rescore(nbest, lm, 1.0)[0][0] == "turn on the kitchen lights"
    f = m.fused_score(-3.0, ["a", "b"], lm, 0.5, 1.0)
    assert abs(f - (-3 + 0.5 * lm.score(["a", "b"]) + 2)) < 1e-12


def test_bias_bonus():
    w = "call aditi raikar and aditi now".split()
    assert m.bias_bonus(w, ["aditi raikar", "aditi"], 2.0) == 6.0
    assert m.bias_bonus(w, ["bob"], 2.0) == 0
