import numpy as np
from helpers import key_of, load

from speechprep import signals as S

m = load(key_of(__file__))
FS = 16000


def test_adpcm_roundtrip_quality_and_bits():
    x, _, _ = S.synth_utterance(2.0, seed=4)
    x *= 0.3
    for bits, min_snr in ((2, 3), (4, 15), (5, 20)):
        c = m.adpcm_encode(x, bits)
        L = 2 ** (bits - 1)
        assert c.min() >= -L and c.max() <= L - 1
        y = m.adpcm_decode(c, bits)
        assert S.snr_db(x, y) > min_snr, bits
    y4 = m.adpcm_decode(m.adpcm_encode(x, 4), 4)
    y5 = m.adpcm_decode(m.adpcm_encode(x, 5), 5)
    assert S.snr_db(x, y5) > S.snr_db(x, y4)


def test_pitch_and_concealment():
    t = np.arange(2000) / FS
    x = np.sign(np.sin(2 * np.pi * 125 * t)) * 0.5        # period 128 samples
    assert m.pitch_period(x[-640:]) == 128
    rep = m.conceal_frame(x[:1600], 320)
    assert len(rep) == 320
    np.testing.assert_allclose(rep, np.tile(x[1600 - 128:1600], 3)[:320])
