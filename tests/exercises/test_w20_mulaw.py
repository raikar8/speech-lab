import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_roundtrip_and_range():
    x = np.linspace(-1, 1, 1001)
    q = m.mulaw_encode(x)
    assert q.min() == 0 and q.max() == 255 and q.dtype.kind == "i"
    assert np.max(np.abs(m.mulaw_decode(q) - x)) < 0.025
    assert m.mulaw_encode(np.array([0.0]))[0] in (127, 128)


def test_mulaw_beats_linear_on_quiet_signals():
    rng = np.random.default_rng(0)
    x = np.clip(0.02 * rng.laplace(size=20000), -1, 1)
    e_mu = np.mean((m.mulaw_decode(m.mulaw_encode(x)) - x) ** 2)
    e_lin = np.mean((m.linear_decode(m.linear_encode(x)) - x) ** 2)
    assert e_mu < e_lin / 4
