import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_frame_metrics():
    t = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    p = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1], bool)
    r = m.frame_metrics(p, t)
    assert r["miss"] == 0.5 and r["false_alarm"] == 0.25 and abs(r["precision"] - 2 / 3) < 1e-12
    assert abs(r["f1"] - 4 / 7) < 1e-12
    assert m.frame_metrics(np.zeros(4, bool), np.zeros(4, bool))["precision"] == 0.0


def test_roc_and_segments():
    s = np.array([0.1, 0.9, 0.8, 0.2])
    fa, hit = m.roc_points(s, np.array([0, 1, 1, 0], bool), [0.5, 0.0])
    np.testing.assert_allclose(fa, [0, 1]); np.testing.assert_allclose(hit, [1, 1])
    assert m.segments([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]


def test_latency():
    truth = np.zeros(50, bool); truth[10:20] = True; truth[30:40] = True
    pred = np.zeros(50, bool); pred[12:23] = True; pred[31:44] = True
    assert m.onset_offset_latency(pred, truth) == (1.5, 3.5)
    assert np.isnan(m.onset_offset_latency(np.zeros(50, bool), truth)[0])
