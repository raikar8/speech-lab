import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_frames_and_stft_shape():
    x = np.arange(1000.0)
    F = m.frame(x, 400, 160)
    assert F.shape == (4, 400) and F[1, 0] == 160
    X = m.stft(np.random.default_rng(0).normal(size=4000), 512, 128)
    assert X.shape == (1 + (4000 - 512) // 128, 257) and np.iscomplexobj(X)


def test_stft_matches_reference():
    x = np.random.default_rng(1).normal(size=2048)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(256) / 256)
    np.testing.assert_allclose(m.stft(x, 256, 64)[3], np.fft.rfft(x[192:448] * w), atol=1e-9)


def test_perfect_reconstruction():
    x = np.random.default_rng(2).normal(size=8000)
    for hop in (128, 256):
        y = m.istft(m.stft(x, 512, hop), 512, hop, len(x))
        sl = slice(512, 8000 - 512 - 256)
        np.testing.assert_allclose(y[sl], x[sl], atol=1e-8)
