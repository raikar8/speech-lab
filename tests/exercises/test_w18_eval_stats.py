import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_mos_ci():
    mean, hw = m.mos_ci([3, 4, 4, 5, 3, 4])
    assert abs(mean - 23 / 6) < 1e-12
    assert abs(hw - 2.5705818 * np.std([3, 4, 4, 5, 3, 4], ddof=1) / np.sqrt(6)) < 1e-6
    t = np.array([[4, 4, np.nan], [2, 3, 1], [5, 5, 5]])
    mm, _ = m.listener_mos_ci(t)
    assert abs(mm - np.mean([4, 2, 5])) < 1e-12


def test_bootstrap_ci_contains_estimate_and_shrinks():
    rng = np.random.default_rng(0)
    words = rng.integers(5, 20, 2000)
    err = rng.binomial(words, 0.08)
    w = m.corpus_wer(err, words)
    lo, hi = m.bootstrap_wer_ci(err, words)
    assert lo < w < hi and hi - lo < 0.01
    lo2, hi2 = m.bootstrap_wer_ci(err[:200], words[:200])
    assert hi2 - lo2 > 2 * (hi - lo)
    assert m.bootstrap_wer_ci(err, words, seed=5) == m.bootstrap_wer_ci(err, words, seed=5)


def test_paired_bootstrap_detects_real_improvement_only():
    rng = np.random.default_rng(1)
    words = rng.integers(5, 20, 1500)
    hard = rng.gamma(0.5, 2, 1500)
    ea = rng.binomial(words, np.clip(0.06 * hard, 0, 1))
    eb = rng.binomial(words, np.clip(0.06 * hard * 0.8, 0, 1))
    d, lo, hi = m.paired_bootstrap_delta(ea, eb, words)
    assert d < 0 and hi < 0
    d0, lo0, hi0 = m.paired_bootstrap_delta(ea, ea, words)
    assert d0 == 0 and lo0 == 0 and hi0 == 0
