import itertools

import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def _lp(T, V, seed, scale=1.0):
    x = np.random.default_rng(seed).normal(size=(T, V)) * scale
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def _collapse(p):
    out, prev = [], None
    for c in p:
        if c != prev and c != 0:
            out.append(c)
        prev = c
    return tuple(out)


def test_greedy():
    lp = np.log(np.array([[.1, .8, .1], [.1, .8, .1], [.9, .05, .05], [.1, .8, .1], [.2, .1, .7]]))
    assert m.greedy(lp) == [1, 1, 2]


def test_prefix_scores_exact_with_full_beam():
    lp = _lp(4, 3, 0)
    exact = {}
    for p in itertools.product(range(3), repeat=4):
        y = _collapse(p)
        exact[y] = np.logaddexp(exact.get(y, -np.inf), sum(lp[t, p[t]] for t in range(4)))
    res = dict(m.prefix_beam_search(lp, beam=1000))
    for y, v in exact.items():
        assert abs(res[y] - v) < 1e-9
    best = max(exact, key=exact.get)
    assert m.prefix_beam_search(lp, beam=1000)[0][0] == best


def test_beam_beats_greedy_case():
    lp = np.log(np.array([[0.45, 0.30, 0.25], [0.45, 0.30, 0.25]]))
    assert m.greedy(lp) == []
    assert m.prefix_beam_search(lp, beam=5)[0][0] == (1,)
