import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_carrier_and_embed_shape():
    c = m.carrier(100, 3)
    assert set(np.unique(c)) <= {-1.0, 1.0} and len(c) == 100
    np.testing.assert_array_equal(c, m.carrier(100, 3))
    x = np.zeros(1003)
    y = m.embed(x, [1, 0, 1], 3, 0.1)
    assert len(y) == 1003 and np.all(y[1002:] == 0)
    np.testing.assert_allclose(y[:334], 0.1 * m.carrier(1002, 3)[:334])


def test_detect_in_noise_and_key_secrecy():
    rng = np.random.default_rng(0)
    host = rng.standard_normal(64000)
    bits = rng.integers(0, 2, 32)
    y = m.embed(host, bits, key=11, alpha=0.1)            # watermark 20 dB below the host
    assert abs(m.snr_db(host, y) - 20) < 0.3
    got, sc = m.detect(y, 32, key=11)
    assert m.bit_error_rate(got, bits) < 0.05
    _, wrong = m.detect(y, 32, key=12)
    assert np.abs(wrong).mean() < np.abs(sc).mean() / 3
    noisy = y + 0.5 * rng.standard_normal(len(y))
    assert m.bit_error_rate(m.detect(noisy, 32, 11)[0], bits) < 0.15
