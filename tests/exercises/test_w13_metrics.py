import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_snr_and_scale_invariance():
    rng = np.random.default_rng(0)
    s = rng.normal(size=8000)
    n = 0.1 * rng.normal(size=8000)
    assert abs(m.snr(s, s + n) - 10 * np.log10(np.sum(s ** 2) / np.sum(n ** 2))) < 1e-9
    a, b = m.si_sdr(s, s + n), m.si_sdr(s, 3 * (s + n))
    assert abs(a - b) < 1e-9 and m.snr(s, 3 * (s + n)) < 0
    assert m.si_sdr(s, s) > 100


def test_seg_snr_and_improvement():
    s = np.ones(1024); e = s + 0.1
    assert abs(m.seg_snr(s, e) - 20.0) < 1e-6
    assert m.seg_snr(s, s, hi=35) == 35
    rng = np.random.default_rng(1)
    s = rng.normal(size=4000); noisy = s + rng.normal(size=4000); enh = s + 0.1 * rng.normal(size=4000)
    assert m.improvement(s, noisy, enh, m.si_sdr) > 15
