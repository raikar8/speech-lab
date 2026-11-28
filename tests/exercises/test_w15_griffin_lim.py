import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_convergence_improves():
    t = np.arange(8000) / 16000
    x = np.sin(2 * np.pi * 300 * t) + 0.5 * np.sin(2 * np.pi * 1250 * t) * (t > 0.2)
    mag = np.abs(m.stft(x))
    sc = [m.spectral_convergence(mag, m.griffin_lim(mag, n, length=len(x))) for n in (0, 5, 30)]
    assert sc[0] > sc[1] >= sc[2] - 1e-6 and sc[2] < 0.3
    y = m.griffin_lim(mag, 3, length=len(x))
    assert y.shape == x.shape
