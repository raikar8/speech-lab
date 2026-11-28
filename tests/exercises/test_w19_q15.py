import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_conversion_and_mul():
    assert m.to_q15([0.5, -1.0, 1.0]).tolist() == [16384, -32768, 32767]
    assert m.q15_mul(16384, 16384) == 8192
    assert m.q15_mul(-32768, -32768) == 32767
    assert abs(m.from_q15(m.q15_mul(m.to_q15(0.3), m.to_q15(-0.7))) + 0.21) < 1e-4


def test_fir_matches_float_and_saturates():
    rng = np.random.default_rng(0)
    x = 0.3 * rng.uniform(-1, 1, 2000)
    h = np.hanning(15); h /= h.sum()
    y = m.from_q15(m.fir_q15(m.to_q15(x), m.to_q15(h)))
    ref = np.convolve(x, h)[:2000]
    assert 10 * np.log10(np.sum(ref ** 2) / np.sum((y - ref) ** 2)) > 70
    big = m.fir_q15(m.to_q15(np.full(10, 0.9)), m.to_q15([0.9, 0.9]))
    assert big.max() == 32767
    assert m.wrap16(32768) == -32768 and m.wrap16(-32769) == 32767
