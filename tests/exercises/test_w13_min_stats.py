import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_tracks_noise_under_speech():
    rng = np.random.default_rng(0)
    F, B = 400, 8
    noise = np.where(np.arange(F)[:, None] < 200, 1.0, 4.0) * np.ones((F, B))
    P = noise * rng.exponential(1.0, (F, B))
    on = (np.arange(F) // 25) % 2 == 1
    P[on] += 30 * rng.exponential(1.0, (on.sum(), B))
    est = m.track(P, window=60, bias=1.5)
    assert est.shape == P.shape
    assert 0.3 < est[150].mean() < 3.0
    assert 1.5 < est[390].mean() < 12.0


def test_ring_buffer_bounded():
    t = m.MinStatsTracker(4, window=5)
    for _ in range(100):
        t.update(np.ones(4))
    assert t.buf.shape[0] == 5
