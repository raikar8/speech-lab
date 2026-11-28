import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_gains():
    Y, N = np.array([4.0, 1.0, 0.5]), np.ones(3)
    np.testing.assert_allclose(m.spectral_subtraction_gain(Y, N), [np.sqrt(0.75), 0, 0], atol=1e-5)
    np.testing.assert_allclose(m.spectral_subtraction_gain(Y, N, floor=0.1), [np.sqrt(0.75), 0.1, 0.1], atol=1e-6)
    np.testing.assert_allclose(m.wiener_gain(np.array([1.0, 9.0, 0.0]), 0.05), [0.5, 0.9, 0.05])


def test_decision_directed_and_stream_agree():
    rng = np.random.default_rng(0)
    noise = np.full(16, 2.0)
    P = noise * rng.exponential(1.0, (50, 16))
    P[20:30] += 50
    xi, G = m.decision_directed(P, noise)
    assert xi.shape == G.shape == P.shape
    assert G[25].mean() > 0.8 and G[5].mean() < 0.3
    G2 = np.array([g for _, g in m.enhance_frame_stream(P, noise)])
    np.testing.assert_allclose(G, G2)
    # first frame: A2_prev = 0
    np.testing.assert_allclose(xi[0], np.maximum(0.02 * np.maximum(P[0] / noise - 1, 0), 10 ** -2.5))
