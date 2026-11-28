import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_mix_snr_exact():
    rng = np.random.default_rng(0)
    s, n = rng.normal(size=8000), rng.normal(size=9000) * 5
    y, sn = m.mix_at_snr(s, n, 7.0)
    assert len(y) == 8000
    assert abs(10 * np.log10(np.mean(s ** 2) / np.mean(sn ** 2)) - 7.0) < 1e-9
    act = np.zeros(8000, bool); act[:2000] = True
    s2 = s.copy(); s2[2000:] = 0
    _, sn2 = m.mix_at_snr(s2, n, 0.0, act)
    assert abs(10 * np.log10(np.mean(s2[act] ** 2) / np.mean(sn2 ** 2))) < 1e-9


def test_rir_and_rt60():
    h = m.synth_rir(0.5, 16000, seed=1)
    assert len(h) == 9600 and abs(np.abs(h).max() - 1) < 1e-12
    edc = m.schroeder_db(h)
    assert edc[0] == 0 and np.all(np.diff(edc) <= 1e-9)
    assert abs(m.estimate_rt60(h, 16000) - 0.5) < 0.08
