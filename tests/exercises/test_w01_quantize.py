import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_quantize_grid_and_rule():
    t = np.arange(16000) / 16000
    x = 0.999 * np.sin(2 * np.pi * 441 * t)
    for b in (6, 8, 12):
        q = m.quantize(x, b)
        step = 2 / 2 ** b
        assert np.allclose(np.round(q / step), q / step)
        assert q.max() <= 1 - step + 1e-12 and q.min() >= -1
        assert abs(m.snr_db(x, q) - (6.02 * b + 1.76)) < 1.5


def test_dbfs_and_bits():
    assert abs(m.dbfs(np.ones(100))) < 1e-9
    assert abs(m.dbfs(0.1 * np.ones(100)) + 20) < 1e-9
    assert m.bits_needed(96) == 16 and m.bits_needed(50) == 9
