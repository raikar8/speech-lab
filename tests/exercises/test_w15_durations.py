import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_length_regulator():
    h = np.arange(6).reshape(3, 2)
    out = m.length_regulate(h, [2, 0, 3])
    assert out.shape == (5, 2) and out[1].tolist() == [0, 1] and out[2].tolist() == [4, 5]
    assert m.scale_durations([4, 0, 3], 2.0).tolist() == [2, 0, 2]
    assert m.scale_durations([1], 4.0).tolist() == [1]


def test_mas_recovers_durations():
    rng = np.random.default_rng(0)
    true = np.repeat(np.arange(5), [3, 6, 2, 8, 4])
    L = np.where(np.arange(5)[:, None] == true[None], 0.0, -3.0) + 0.3 * rng.normal(size=(5, len(true)))
    a = m.mas(L)
    assert a[0] == 0 and a[-1] == 4 and np.all(np.diff(a) >= 0) and np.all(np.diff(a) <= 1)
    assert m.durations_from_alignment(a, 5).tolist() == [3, 6, 2, 8, 4]
