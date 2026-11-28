import numpy as np
from helpers import key_of, load

from speechprep import coding as C
from speechprep import signals as S

m = load(key_of(__file__))


def _a():
    x, _, _ = S.synth_utterance(2.0, seed=3)
    return C.lpc(x[9000:9320], 10)


def test_roundtrip_and_interlacing():
    a = _a()
    lsf = m.lpc_to_lsf(a)
    assert len(lsf) == 10 and np.all(np.diff(lsf) > 0) and lsf[0] > 0 and lsf[-1] < np.pi
    np.testing.assert_allclose(m.lsf_to_lpc(lsf), a, atol=1e-8)
    assert m.is_stable(a)


def test_any_ordered_lsf_set_is_stable():
    rng = np.random.default_rng(0)
    for _ in range(20):
        lsf = np.sort(rng.uniform(0.05, np.pi - 0.05, 10))
        assert m.is_stable(m.lsf_to_lpc(lsf))


def test_spectral_distortion_falls_with_bits():
    a = _a()
    sd = [m.spectral_distortion(a, m.lsf_to_lpc(C.quantize_lsf(m.lpc_to_lsf(a), b))) for b in (3, 5, 7)]
    assert sd[0] > sd[1] > sd[2]
    assert m.spectral_distortion(a, a) == 0
