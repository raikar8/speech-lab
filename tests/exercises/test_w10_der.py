import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_perfect_up_to_relabelling():
    ref = np.array([-1, 0, 0, 1, 1, -1, 2, 2])
    hyp = np.array([-1, 7, 7, 3, 3, -1, 9, 9])
    assert m.der(ref, hyp) == 0.0
    assert m.best_mapping(ref, hyp) == {7: 0, 3: 1, 9: 2}


def test_error_components():
    ref = np.array([0, 0, 0, 0, 1, 1, 1, 1, -1, -1])
    hyp = np.array([5, 5, 5, 6, 6, 6, -1, -1, 5, -1])
    # mapping: 5->0, 6->1 ; confusion: frame 3 ; missed: frames 6,7 ; false alarm: frame 8
    assert abs(m.der(ref, hyp) - 4 / 8) < 1e-12
    R, H, M = m.confusion_matrix(ref, hyp)
    assert R == [0, 1] and H == [5, 6] and M.tolist() == [[3, 1], [0, 2]]
