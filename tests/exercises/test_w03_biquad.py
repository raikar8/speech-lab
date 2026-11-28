import numpy as np
import scipy.signal as sps
from helpers import key_of, load

m = load(key_of(__file__))


def test_peaking_gain_at_f0_and_unity_far_away():
    b, a = m.peaking_coeffs(1000, 2.0, 6.0, 16000)
    assert abs(a[0] - 1) < 1e-12 and len(b) == 3 and len(a) == 3
    _, H = sps.freqz(b, a, [1000, 20, 7900], fs=16000)
    db = 20 * np.log10(np.abs(H))
    assert abs(db[0] - 6.0) < 1e-6
    assert abs(db[1]) < 0.1 and abs(db[2]) < 0.2
    b0, a0 = m.peaking_coeffs(1000, 2.0, 0.0, 16000)
    np.testing.assert_allclose(b0, a0)          # 0 dB = identity


def test_df2t_matches_lfilter_and_blocks():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1000)
    b, a = m.peaking_coeffs(500, 0.7, -9.0, 16000)
    y, _ = m.biquad_df2t(b, a, x)
    np.testing.assert_allclose(y, sps.lfilter(b, a, x), atol=1e-10)
    y1, st = m.biquad_df2t(b, a, x[:333])
    y2, _ = m.biquad_df2t(b, a, x[333:], st)
    np.testing.assert_allclose(np.r_[y1, y2], y, atol=1e-12)


def test_cascade():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500)
    secs = [m.peaking_coeffs(f, 1.0, g, 16000) for f, g in [(200, 4), (1000, -6), (4000, 3)]]
    ref = x
    for b, a in secs:
        ref = sps.lfilter(b, a, ref)
    np.testing.assert_allclose(m.cascade(secs, x), ref, atol=1e-10)
