import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))
FS = 16000


def test_envelope_and_activity():
    e = m.envelope(np.ones(16000), FS)
    assert abs(e[-1] - 1) < 1e-6 and e[0] < 0.01
    a = m.activity(np.array([0, 1, 0, 0, 0, 0]), 0.5, 2)
    assert a.tolist() == [False, True, True, True, False, False]


def test_active_level_ignores_silence():
    t = np.arange(FS) / FS
    tone = 0.1 * np.sin(2 * np.pi * 300 * t)       # RMS −23.0 dB
    a1, act1 = m.active_level(tone, FS)
    padded = np.r_[np.zeros(3 * FS), tone, np.zeros(3 * FS)]
    a2, act2 = m.active_level(padded, FS)
    rms_db = 10 * np.log10(np.mean(padded ** 2))
    assert abs(a1 - (-23.01)) < 0.5
    assert abs(a2 - a1) < 1.5                      # plain RMS would be 8.5 dB lower
    assert rms_db < a2 - 7
    assert 0.1 < act2 < 0.25


def test_normalize():
    rng = np.random.default_rng(0)
    x = np.r_[np.zeros(8000), 0.3 * rng.standard_normal(16000), np.zeros(8000)]
    y = m.normalize(x, FS, -26)
    assert abs(m.active_level(y, FS)[0] + 26) < 0.05
