import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))
FS = 16000


def test_static_curve():
    lin = np.array([30.0, 50.0, 70.0, 90.0])
    out = m.static_curve(lin, 20, 50, 2)
    np.testing.assert_allclose(out, [50, 70, 80, 90])
    lin = np.linspace(20, 100, 41)
    assert abs(m.compression_ratio_from_curve(lin, m.static_curve(lin, 15, 45, 3)) - 3) < 1e-9


def test_level_detector_attack_release():
    p = np.r_[np.full(1600, 1e-4), np.full(1600, 1.0), np.full(16000, 1e-4)]
    lev = m.level_detector(p, FS, 5, 200)
    i = np.argmax(lev > 1 - 1 / np.e * 1.0001)          # reaches 63 % after ~1 time constant
    assert 1600 + 60 < i < 1600 + 100                     # 5 ms = 80 samples
    j = np.argmax(lev[3200:] < np.exp(-1) * lev[3199])    # decays to 1/e after ~200 ms = 3200 samples
    assert 3000 < j < 3400
    assert lev[0] == p[0]


def test_gain_reduces_for_loud_input():
    t = np.arange(FS) / FS
    soft = 0.001 * np.sin(2 * np.pi * 1000 * t)
    loud = 0.3 * np.sin(2 * np.pi * 1000 * t)
    gs = m.wdrc_gain_db(soft, FS, 25, 45, 3, offset_db=100)[-100:].mean()
    gl = m.wdrc_gain_db(loud, FS, 25, 45, 3, offset_db=100)[-100:].mean()
    assert abs(gs - 25) < 0.5           # soft input (~37 dB) is below the 45 dB threshold: full linear gain
    L = 10 * np.log10(0.3 ** 2 / 2) + 100
    assert abs(gl - (m.static_curve(L, 25, 45, 3) - L)) < 2.0   # fast attack over-reads a sine a little
    assert gl < gs - 10
