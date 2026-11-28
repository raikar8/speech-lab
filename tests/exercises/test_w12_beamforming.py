import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_steering_and_das():
    a = m.steering_vector(1000, 90, 4, 0.05)
    np.testing.assert_allclose(a, np.ones(4), atol=1e-12)
    a0 = m.steering_vector(1000, 0, 2, 0.0343)
    assert abs(a0[1] - np.exp(-2j * np.pi * 0.1)) < 1e-9
    w = m.das_weights(2000, 60, 6, 0.04)
    assert abs(abs(m.response(w, 2000, 60, 6, 0.04)) - 1) < 1e-9
    p = m.beam_pattern(w, 2000, [60, 120], 6, 0.04)
    assert p[0] > p[1]


def test_mvdr_nulls_interferer():
    M, d, f = 6, 0.04, 1500
    a_t, a_i = m.steering_vector(f, 90, M, d), m.steering_vector(f, 30, M, d)
    R = 100 * np.outer(a_i, a_i.conj()) + 0.01 * np.eye(M)
    w = m.mvdr_weights(R, a_t)
    assert abs(m.response(w, f, 90, M, d) - 1) < 1e-9
    assert abs(m.response(w, f, 30, M, d)) < 1e-3
    assert abs(m.spatial_alias_freq(0.04) - 4287.5) < 1e-6
