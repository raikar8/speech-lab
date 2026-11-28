import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_cosine_and_enroll():
    a = np.array([[1.0, 0], [0, 2.0]]); b = np.array([[2.0, 0], [1.0, 0]])
    np.testing.assert_allclose(m.cosine(a, b), [1.0, 0.0])
    e = m.enroll([[1, 0], [0, 1]])
    np.testing.assert_allclose(e, [2 ** -0.5, 2 ** -0.5])


def test_eer_separable_and_overlapping():
    assert m.eer(np.array([0.8, 0.9]), np.array([0.1, 0.2]))[0] == 0.0
    rng = np.random.default_rng(0)
    tgt, non = rng.normal(1, 1, 20000), rng.normal(-1, 1, 20000)
    e, th = m.eer(tgt, non)
    assert abs(e - 0.1587) < 0.01 and abs(th) < 0.05


def test_min_dcf():
    rng = np.random.default_rng(1)
    tgt, non = rng.normal(2, 1, 3000), rng.normal(0, 1, 3000)
    d = m.min_dcf(tgt, non, p_target=0.5)
    assert 0 < d <= 1
    assert m.min_dcf(np.array([1.0]), np.array([0.0])) == 0
