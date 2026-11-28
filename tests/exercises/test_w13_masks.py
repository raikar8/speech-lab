import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def _sn():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(20, 30)) + 1j * rng.normal(size=(20, 30))
    N = 0.7 * (rng.normal(size=(20, 30)) + 1j * rng.normal(size=(20, 30)))
    return S, N


def test_masks_values():
    S, N = _sn()
    assert set(np.unique(m.ibm(S, N))) <= {0.0, 1.0}
    r = m.irm(S, N)
    assert r.min() >= 0 and r.max() <= 1
    np.testing.assert_allclose(m.irm(S, N, beta=1.0), np.abs(S) ** 2 / (np.abs(S) ** 2 + np.abs(N) ** 2 + 1e-12))
    p = m.psm(S, N)
    assert p.min() >= 0 and p.max() <= 1


def test_cirm_reconstructs_exactly():
    S, N = _sn()
    np.testing.assert_allclose(m.apply_mask(m.cirm(S, N), S + N), S, atol=1e-9)
    e_irm = np.linalg.norm(m.apply_mask(m.irm(S, N), S + N) - S)
    e_psm = np.linalg.norm(m.apply_mask(m.psm(S, N, clip=(-10, 10)), S + N) - S)
    assert e_psm < e_irm
