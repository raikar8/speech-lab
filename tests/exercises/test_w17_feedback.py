import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_comb():
    np.testing.assert_allclose(m.comb_notches(0.005, 1000), [100, 300, 500, 700, 900])
    assert m.comb_db(np.array([100.0]), 0.005, 0)[0] < -100
    assert abs(m.comb_db(np.array([200.0]), 0.005, 0)[0] - 20 * np.log10(2)) < 1e-9
    assert abs(m.comb_db(np.array([100.0]), 0.005, -6)[0] - 20 * np.log10(1 - 10 ** (-6 / 20))) < 1e-9


def test_msg_and_stability():
    h = np.zeros(32)
    h[5] = 0.05                               # flat |H| = 0.05 → MSG = 26 dB
    assert abs(m.msg_db(h) - 26.02) < 0.01
    assert m.is_stable(20, h) and not m.is_stable(30, h)
    rng = np.random.default_rng(0)
    h2 = 0.02 * rng.standard_normal(48) * np.exp(-np.arange(48) / 8)
    est = 0.9 * h2 + 1e-5 * rng.standard_normal(48)   # a canceller that has converged to within 10 %
    gain = m.added_stable_gain(h2, est)
    assert 17 < gain < 23
    assert abs(m.added_stable_gain(h2, np.zeros(10))) < 1e-9
