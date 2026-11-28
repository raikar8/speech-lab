import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_scales_and_roundtrip():
    W = np.array([[1.0, -2.0], [0.01, 0.02]])
    assert abs(m.scale_per_tensor(W) - 2 / 127) < 1e-12
    np.testing.assert_allclose(m.scale_per_channel(W)[:, 0], [2 / 127, 0.02 / 127])
    q = m.quantize(W, m.scale_per_channel(W))
    assert q.dtype == np.int8 and q.max() <= 127 and q.min() >= -127


def test_per_channel_beats_per_tensor():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(32, 64)) * np.geomspace(0.01, 1, 32)[:, None]
    st, sc = m.scale_per_tensor(W), m.scale_per_channel(W)
    snr_t = m.weight_snr_db(W, m.dequantize(m.quantize(W, st), st))
    snr_c = m.weight_snr_db(W, m.dequantize(m.quantize(W, sc), sc))
    assert snr_c > snr_t + 5 and snr_c > 38


def test_int8_linear_close_to_float():
    rng = np.random.default_rng(1)
    x, W, b = rng.normal(size=(10, 64)), rng.normal(size=(16, 64)), rng.normal(size=16)
    y, ref = m.int8_linear(x, W, b), x @ W.T + b
    assert y.shape == (10, 16)
    assert 10 * np.log10(np.sum(ref ** 2) / np.sum((y - ref) ** 2)) > 30
