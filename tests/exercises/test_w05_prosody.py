import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))
HOP = 0.01


def test_semitones():
    st = m.to_semitones(np.array([100.0, 200.0, np.nan, 50.0]), ref=100.0)
    np.testing.assert_allclose(st[[0, 1, 3]], [0, 12, -12])
    assert np.isnan(st[2])
    assert abs(np.nanmedian(m.to_semitones(np.array([90.0, 120.0, 150.0])))) < 1e-12


def test_declination_and_questions():
    t = np.arange(150) * HOP
    statement = 140 * 2 ** (-2.0 * t / 12)          # falls 2 semitones per second
    statement[::7] = np.nan                         # some unvoiced frames
    assert abs(m.declination(statement, HOP) + 2.0) < 1e-6
    assert not m.is_question(statement, HOP)
    q = 140 * 2 ** (np.where(t > 1.2, 20 * (t - 1.2), 0) / 12)  # rises ~6 st in the last 0.3 s
    assert m.final_rise(q, HOP) > 2 and m.is_question(q, HOP)
