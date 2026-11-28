import numpy as np
import scipy.signal as sps
from helpers import key_of, load

m = load(key_of(__file__))
rng = np.random.default_rng(0)
H = rng.standard_normal(16) * np.exp(-np.arange(16) / 4)


def _data(n, colored):
    x = rng.standard_normal(n)
    if colored:
        x = sps.lfilter([1], [1, -0.95], x)
    d = np.convolve(x, H)[:n] + 1e-3 * rng.standard_normal(n)
    return x, d


def test_first_error_and_misalignment():
    x, d = _data(50, False)
    w, e = m.nlms(x, d, 16)
    assert abs(e[0] - d[0]) < 1e-12
    assert abs(m.misalignment_db(H, np.zeros(16))) < 1e-9
    assert abs(m.misalignment_db(H, H * 0.9) - 20 * np.log10(0.1)) < 1e-6


def test_both_converge_on_white_noise():
    x, d = _data(4000, False)
    assert m.misalignment_db(H, m.nlms(x, d, 16, 0.5)[0]) < -30
    assert m.misalignment_db(H, m.rls(x, d, 16)[0]) < -40


def test_rls_beats_nlms_on_coloured_input():
    x, d = _data(800, True)
    a = m.misalignment_db(H, m.nlms(x, d, 16, 0.5)[0])
    b = m.misalignment_db(H, m.rls(x, d, 16)[0])
    assert b < a - 10
