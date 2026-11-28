import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_dft_matches_fft():
    x = np.random.default_rng(0).normal(size=64) + 1j * np.random.default_rng(1).normal(size=64)
    np.testing.assert_allclose(m.dft(x), np.fft.fft(x), atol=1e-9)
    np.testing.assert_allclose(m.idft(m.dft(x)), x, atol=1e-9)


def test_bins_and_peak():
    np.testing.assert_allclose(m.bin_frequencies(8, 16000), [0, 2000, 4000, 6000, 8000])
    t = np.arange(256) / 8000
    assert abs(m.peak_frequency(np.sin(2 * np.pi * 1000 * t) + 3, 8000) - 1000) < 1e-6
