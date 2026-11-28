import itertools

import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def _brute(lpi, lA, lB):
    T, S = lB.shape
    best, tot, bp = -np.inf, [], None
    for p in itertools.product(range(S), repeat=T):
        s = lpi[p[0]] + lB[0, p[0]] + sum(lA[p[t - 1], p[t]] + lB[t, p[t]] for t in range(1, T))
        tot.append(s)
        if s > best:
            best, bp = s, list(p)
    tot = np.array(tot); mx = tot.max()
    return np.log(np.exp(tot - mx).sum()) + mx, best, bp


def test_against_brute_force():
    rng = np.random.default_rng(0)
    S, T = 3, 5
    A = rng.random((S, S)); A /= A.sum(1, keepdims=True)
    pi = rng.random(S); pi /= pi.sum()
    lB = np.log(rng.random((T, S)))
    ll, best, bp = _brute(np.log(pi), np.log(A), lB)
    assert abs(m.forward(np.log(pi), np.log(A), lB) - ll) < 1e-9
    path, lp = m.viterbi(np.log(pi), np.log(A), lB)
    assert abs(lp - best) < 1e-9 and path == bp


def test_long_sequence_and_topology():
    A = m.left_to_right(3, 0.9)
    assert A[0, 0] == np.log(0.9) and A[2, 2] == 0 and A[1, 0] == -np.inf
    T = 1000
    lB = np.full((T, 3), -50.0)
    lB[:300, 0] = lB[300:700, 1] = lB[700:, 2] = -1.0
    path, _ = m.viterbi(np.log([1.0, 1e-300, 1e-300]), A, lB)
    assert path[299] == 0 and path[300] == 1 and path[700] == 2
    assert np.isfinite(m.forward(np.log([1.0, 1e-300, 1e-300]), A, lB))
