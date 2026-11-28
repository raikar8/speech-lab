import numpy as np
from helpers import key_of, load

from speechprep import signals as S

m = load(key_of(__file__))
SR = 16000


def _syl(o, seed=3, vot=None):
    y, labs = S.synth_syllable(o, "ɑ (father)", 120, 110, seed=seed, vot=vot)
    return np.r_[np.zeros(1600), y], labs


def test_energy_and_burst():
    e = m.short_time_energy(np.ones(200), 80, 16)
    assert len(e) == 8 and np.allclose(e, 80)
    for o in "tb":
        y, labs = _syl(o)
        b = m.burst_onset(y, SR)
        # burst comes after 0.1 s of silence plus the closure (40–70 ms) — the voice bar of /b/ must not trigger it
        assert 0.135 < b < 0.18, (o, b)
    lb = m.low_band_energy(np.sin(2 * np.pi * 200 * np.arange(4000) / SR), SR)
    hb = m.low_band_energy(np.sin(2 * np.pi * 3000 * np.arange(4000) / SR), SR)
    assert lb.min() > 1e3 * hb.max()


def test_vot_separates_voiced_and_voiceless():
    # frame-centre timing adds ~10 ms of bias, so the boundary sits near 40 ms instead of ~25–30 ms
    for seed in (1, 2, 3):
        for o in "bdg":
            assert m.vot_ms(_syl(o, seed)[0], SR) < 40
        for o in "ptk":
            assert m.vot_ms(_syl(o, seed)[0], SR) > 50


def test_vot_tracks_continuum():
    v = [m.vot_ms(_syl("t", vot=t / 1000)[0], SR) for t in (20, 50, 80)]
    assert v[0] < v[1] < v[2]
    assert abs(v[2] - 80) < 20


def test_centroid_orders_fricatives():
    c = {k: m.spectral_centroid(S.fricative(k, 0.15, seed=1), SR) for k in ("s", "sh", "h")}
    assert c["s"] > c["sh"] > c["h"]
    t = np.arange(4000) / SR
    assert abs(m.spectral_centroid(np.sin(2 * np.pi * 1000 * t), SR) - 1000) < 30
