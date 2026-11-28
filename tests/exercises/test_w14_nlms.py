import numpy as np
from scipy import signal as sps
from helpers import key_of, load

m = load(key_of(__file__))


def test_converges_on_echo_path():
    rng = np.random.default_rng(0)
    far = rng.normal(size=8000)
    h = np.r_[np.zeros(3), 0.8, -0.3, 0.2, np.zeros(10), 0.05]
    echo = sps.lfilter(h, [1], far)
    e, w = m.run(far, echo, 32, 0.5)
    np.testing.assert_allclose(w[:len(h)], h, atol=1e-3)
    assert m.erle_db(echo[-2000:], e[-2000:]) > 40


def test_freeze_and_stream_api():
    rng = np.random.default_rng(1)
    far = rng.normal(size=3000)
    echo = 0.5 * np.r_[0, far[:-1]]
    near = np.zeros(3000); near[1500:] = rng.normal(size=1500)
    _, w_bad = m.run(far, echo + near, 8, 0.8)
    _, w_ok = m.run(far, echo + near, 8, 0.8, freeze=near != 0)
    assert abs(w_ok[1] - 0.5) < abs(w_bad[1] - 0.5)
    f = m.NLMS(4)
    assert f.process(1.0, 0.0) == 0.0 and f.x_buf[0] == 1.0
