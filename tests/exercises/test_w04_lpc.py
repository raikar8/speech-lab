import numpy as np
from scipy import signal as sps
from helpers import key_of, load

m = load(key_of(__file__))


def test_levinson_matches_solve():
    x = np.random.default_rng(0).normal(size=600)
    x = sps.lfilter([1], [1, -1.3, 0.7], x)
    r = m.autocorr(x, 6)
    a, err = m.levinson(r, 6)
    R = np.array([[r[abs(i - j)] for j in range(6)] for i in range(6)])
    np.testing.assert_allclose(a[1:], -np.linalg.solve(R, r[1:]), atol=1e-8)
    assert a[0] == 1 and err > 0


def test_formants_of_synthetic_vowel():
    sr = 16000
    pulses = np.zeros(4000); pulses[::120] = 1.0
    y = pulses
    for f, bw in [(700, 80), (1200, 90), (2500, 120)]:
        rr = np.exp(-np.pi * bw / sr)
        y = sps.lfilter([1], [1, -2 * rr * np.cos(2 * np.pi * f / sr), rr * rr], y)
    a, _ = m.lpc(y[1000:1512], 12)
    f = m.formants(a, sr)
    for target in (700, 1200, 2500):
        assert np.min(np.abs(f - target)) < 80, (target, f)
