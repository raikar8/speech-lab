import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_pit_finds_permutation():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(3, 2000))
    est = ref[[2, 0, 1]] + 0.05 * rng.normal(size=(3, 2000))
    loss, perm = m.pit_bruteforce(est, ref)
    assert perm == (1, 2, 0)
    np.testing.assert_allclose(m.reorder(est, perm), ref, atol=0.3)
    loss2, perm2 = m.pit_hungarian(est, ref)
    assert perm2 == perm and abs(loss - loss2) < 1e-9 and loss < -20


def test_fixed_order_is_worse():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(2, 1000))
    est = ref[::-1].copy()
    L = m.pairwise_loss(est, ref)
    assert np.mean(np.diag(L)) > m.pit_bruteforce(est, ref)[0] + 50
