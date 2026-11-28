import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_mel_roundtrip():
    f = np.array([0.0, 440.0, 1000.0, 8000.0])
    np.testing.assert_allclose(m.mel_to_hz(m.hz_to_mel(f)), f, atol=1e-6)
    assert abs(m.hz_to_mel(1000.0) - 999.99) < 0.1


def test_filterbank_shape_and_peaks():
    fb = m.mel_filterbank(40, 512, 16000)
    assert fb.shape == (40, 257) and fb.min() >= 0 and fb.max() <= 1 + 1e-12
    peaks = fb.argmax(1)
    assert np.all(np.diff(peaks) >= 0)
    assert fb[20:].max(1).min() > 0.8


def test_dct_orthonormal_and_mfcc():
    D = m.dct2_ortho(40, 40)
    np.testing.assert_allclose(D @ D.T, np.eye(40), atol=1e-10)
    lm = np.random.default_rng(0).normal(size=(5, 40))
    c = m.mfcc(lm, 13)
    assert c.shape == (5, 13)
    np.testing.assert_allclose(c[:, 0], lm.sum(1) / np.sqrt(40), atol=1e-10)
    P = np.abs(np.random.default_rng(1).normal(size=(3, 257))) ** 2
    np.testing.assert_allclose(m.log_mel(P, m.mel_filterbank(40, 512, 16000)),
                               np.log(P @ m.mel_filterbank(40, 512, 16000).T + 1e-10))
