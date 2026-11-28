import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_delay_roundtrip():
    c = np.arange(12).reshape(3, 4)
    d = m.apply_delay(c, -1)
    assert d.shape == (3, 6)
    assert d[0].tolist() == [0, 1, 2, 3, -1, -1] and d[2].tolist() == [-1, -1, 8, 9, 10, 11]
    np.testing.assert_array_equal(m.undo_delay(d, 3), c)


def test_flatten_and_steps():
    c = np.array([[1, 2], [3, 4]])
    assert m.flatten(c).tolist() == [1, 3, 2, 4]
    assert [m.steps_needed(8, 100, p) for p in ("flatten", "parallel", "delay")] == [800, 100, 107]
