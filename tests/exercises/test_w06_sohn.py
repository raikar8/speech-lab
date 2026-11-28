import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_llr_frame():
    p = np.array([1.0, 4.0]); lam = np.ones(2); xi = np.array([1.0, 3.0])
    g = np.minimum(p / lam, 1e4)
    assert abs(m.llr_frame(p, lam, xi) - np.mean(g * xi / (1 + xi) - np.log1p(xi))) < 1e-12


def test_sohn_detects_speech_frames():
    rng = np.random.default_rng(0)
    F, B = 120, 64
    lam = np.linspace(1, 3, B)
    P = lam * rng.exponential(1.0, (F, B))
    P[40:80, 10:30] += 40 * rng.exponential(1.0, (40, 20))
    llr, dec = m.sohn_vad(P, lam.copy())
    assert dec[45:80].mean() > 0.9
    assert dec[:35].mean() < 0.15 and dec[90:].mean() < 0.15
    assert llr[60] > llr[10]
