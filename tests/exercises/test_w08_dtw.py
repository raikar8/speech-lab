import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_identical_and_stretched():
    a = np.array([[0.0], [1.0], [2.0], [3.0]])
    cost, path = m.dtw(a, a)
    assert cost == 0 and path == [(0, 0), (1, 1), (2, 2), (3, 3)]
    b = np.repeat(a, 2, axis=0)
    cost, path = m.dtw(a, b)
    assert cost == 0 and path[0] == (0, 0) and path[-1] == (3, 7)
    assert all(i2 - i1 in (0, 1) and j2 - j1 in (0, 1) for (i1, j1), (i2, j2) in zip(path, path[1:]))


def test_known_cost_and_classify():
    a = np.array([[0.0], [2.0]]); b = np.array([[1.0], [1.0], [2.0]])
    assert abs(m.dtw(a, b)[0] - 2.0) < 1e-12
    rng = np.random.default_rng(0)
    up = np.linspace(0, 1, 20)[:, None]; down = up[::-1]
    q = np.linspace(0, 1, 35)[:, None] + 0.02 * rng.normal(size=(35, 1))
    assert m.classify(q, {"up": up, "down": down}) == "up"
