import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_kmeans_and_nearest():
    X = np.r_[np.zeros((50, 2)), np.ones((50, 2)) * 5]
    C = m.kmeans(X, 2)
    assert sorted(C[:, 0].round(6).tolist()) == [0.0, 5.0]
    assert m.nearest(np.array([[4.9, 5.1]]), C)[0] == int(np.argmax(C[:, 0]))


def test_rvq_error_decreases_and_bitrate():
    X = np.random.default_rng(0).normal(size=(500, 4))
    books = m.train_rvq(X, 4, 16)
    codes = m.encode(X, books)
    assert codes.shape == (4, 500)
    errs = [np.mean((m.decode(codes[:q], books) - X) ** 2) for q in range(1, 5)]
    assert all(b <= a + 1e-12 for a, b in zip(errs, errs[1:])) and errs[-1] < 0.5 * errs[0]
    assert m.bitrate(12.5, 8, 2048) == 1100
    assert m.bitrate(75, 8, 1024) == 6000
