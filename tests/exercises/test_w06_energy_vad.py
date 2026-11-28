import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def _signal():
    rng = np.random.default_rng(0)
    sr = 16000
    x = 0.003 * rng.normal(size=sr * 2)
    t = np.arange(8000) / sr
    x[8000:16000] += 0.5 * np.sin(2 * np.pi * 200 * t)
    x[20000:22000] += 0.006 * rng.normal(size=2000)  # quiet fricative-like noise burst
    return x


def test_energy_and_zcr():
    x = _signal()
    e = m.frame_energy_db(x, 400, 160)
    assert len(e) == 1 + (len(x) - 400) // 160
    assert e[60] > e[10] + 30
    z = m.zero_crossing_rate(np.sign(np.sin(np.arange(1000) * np.pi / 2 + 0.1)), 100, 100)
    assert np.allclose(z, z[0]) and 0.4 < z[0] < 0.6


def test_hangover():
    d = np.array([0, 1, 1, 0, 0, 0, 0, 1, 0, 0], bool)
    np.testing.assert_array_equal(m.hangover(d, 2), [0, 1, 1, 1, 1, 0, 0, 1, 1, 1])


def test_vad_detects_tone_and_fricative():
    x = _signal()
    d = m.vad(x, hang=0)
    assert d[55:95].mean() > 0.9 and d[:40].mean() < 0.1
    assert d[126:134].mean() > 0.5
