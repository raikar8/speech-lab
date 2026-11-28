import numpy as np
import scipy.signal as sps
from helpers import key_of, load

m = load(key_of(__file__))
H = sps.firwin(61, 7200, fs=48000)


def test_reference_and_polyphase_agree():
    rng = np.random.default_rng(0)
    for n in (300, 301, 302):
        x = rng.standard_normal(n)
        ref = m.decimate_reference(x, H, 3)
        assert len(ref) == (n + 2) // 3
        np.testing.assert_allclose(m.polyphase_decimate(x, H, 3), ref, atol=1e-10)


def test_antialiasing_works():
    t = np.arange(48000) / 48000
    x = np.sin(2 * np.pi * 9000 * t)            # would alias to 7 kHz
    y = m.polyphase_decimate(x, H, 3)
    assert np.std(y[100:]) < 0.02 * np.std(x[::3])


def test_streaming_blocks_of_any_size():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(1000)
    d = m.StreamingDecimator(H, 3)
    sizes, out, i = [7, 160, 1, 50, 333], [], 0
    while i < len(x):
        s = sizes[len(out) % len(sizes)]
        out.append(d.process(x[i:i + s]))
        i += s
    np.testing.assert_allclose(np.concatenate(out), m.decimate_reference(x, H, 3), atol=1e-10)
