import itertools

import numpy as np
import pytest
from helpers import key_of, load

m = load(key_of(__file__))


def _lp(T, V, seed):
    x = np.random.default_rng(seed).normal(size=(T, V))
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def test_extend_collapse():
    assert m.extend([3, 3, 5]) == [0, 3, 0, 3, 0, 5, 0]
    assert m.collapse([0, 3, 3, 0, 3, 5, 5, 0]) == [3, 3, 5]


def test_brute_force_small():
    lp = _lp(5, 3, 0)
    for y in ([1], [1, 2], [1, 1]):
        tot = -np.inf
        for p in itertools.product(range(3), repeat=5):
            if m.collapse(list(p)) == y:
                tot = np.logaddexp(tot, sum(lp[t, p[t]] for t in range(5)))
        assert abs(m.ctc_log_likelihood(lp, y) - tot) < 1e-9


def test_against_torch():
    torch = pytest.importorskip("torch")
    lp = _lp(30, 6, 1)
    y = [1, 2, 2, 5, 3]
    ref = torch.nn.functional.ctc_loss(torch.tensor(lp)[:, None], torch.tensor([y]), torch.tensor([30]),
                                       torch.tensor([5]), reduction="sum")
    assert abs(m.ctc_loss(lp, y) - float(ref)) < 1e-6


def test_impossible():
    assert m.ctc_log_likelihood(_lp(2, 3, 2), [1, 1]) == -np.inf
