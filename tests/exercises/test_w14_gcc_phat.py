import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_tdoa_positive_negative():
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    for d in (5, -7, 0):
        y = np.roll(x, d) + 0.05 * rng.normal(size=4000)
        assert m.tdoa(x, y, 20) == d
    lags, cc = m.gcc_phat(x, x, 3)
    assert list(lags) == [-3, -2, -1, 0, 1, 2, 3] and np.argmax(cc) == 3


def test_angle():
    assert abs(m.angle_from_tdoa(0, 16000, 0.1) - 90) < 1e-9
    assert abs(m.angle_from_tdoa(1000, 16000, 0.1)) < 1e-9
