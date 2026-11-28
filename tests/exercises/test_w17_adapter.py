import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_stack_and_count():
    x = np.arange(10 * 2, dtype=float).reshape(10, 2)
    s = m.stack_frames(x, 4)
    assert s.shape == (3, 8)
    assert s[0].tolist() == list(range(8)) and s[2, 4:].tolist() == [0, 0, 0, 0]
    assert m.audio_token_count(30, 50, 2) == 750 and m.audio_token_count(1.01, 12.5, 1) == 13


def test_project_and_splice():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 4))
    W1, b1, W2, b2 = rng.normal(size=(4, 5)), np.zeros(5), rng.normal(size=(5, 6)), np.ones(6)
    y = m.project(x, W1, b1, W2, b2)
    assert y.shape == (3, 6)
    z = x @ W1
    np.testing.assert_allclose(y, 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3))) @ W2 + 1)
    table = np.arange(20, dtype=float).reshape(10, 2)
    audio = -np.ones((3, 2))
    seq, (a, b) = m.splice([1, 2, 9, 3], audio, table, 9)
    assert seq.shape == (6, 2) and (a, b) == (2, 5)
    assert seq[0].tolist() == [2, 3] and seq[5].tolist() == [6, 7] and (seq[2:5] == -1).all()
