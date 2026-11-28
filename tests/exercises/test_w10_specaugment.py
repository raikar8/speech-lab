import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_masks_are_contiguous_and_bounded():
    spec = np.random.default_rng(0).normal(size=(80, 200)) + 5
    for seed in range(20):
        out = m.freq_mask(spec, 15, np.random.default_rng(seed), value=-100)
        rows = np.where((out == -100).all(1))[0]
        assert len(rows) <= 15 and (len(rows) == 0 or np.all(np.diff(rows) == 1))
        out = m.time_mask(spec, 30, np.random.default_rng(seed), value=-100, p=0.1)
        cols = np.where((out == -100).all(0))[0]
        assert len(cols) <= 20
    assert not np.any(spec == -100)


def test_spec_augment_deterministic():
    spec = np.random.default_rng(1).normal(size=(40, 100))
    a, b = m.spec_augment(spec, seed=3), m.spec_augment(spec, seed=3)
    np.testing.assert_array_equal(a, b)
    assert np.isclose(np.sort(np.unique(a[a != spec]))[0], spec.mean()) or np.all(a == spec)
