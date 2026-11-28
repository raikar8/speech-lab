import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_slot_f1_and_task_success():
    ref = [{"contact": "aditi"}, {"value": "21"}, {}]
    hyp = [{"contact": "aditi"}, {"value": "22"}, {"place": "home"}]
    # TP=1, FP=2 (wrong value, spurious place), FN=1 (missed value)
    p, r = 1 / 3, 1 / 2
    assert abs(m.slot_f1(ref, hyp) - 2 * p * r / (p + r)) < 1e-12
    assert m.slot_f1([{}], [{}]) == 0.0
    assert m.task_success(["a", "b", "c"], ["a", "b", "x"], ref, [ref[0], ref[1], {}]) == 2 / 3


def test_wait_k_and_al():
    d = m.wait_k_delays(10, 10, 3)
    assert d.tolist() == [3, 4, 5, 6, 7, 8, 9, 10, 10, 10]
    assert abs(m.average_lagging(d, 10, 10) - 3.0) < 1e-12        # wait-k with equal lengths lags exactly k
    d2 = m.wait_k_delays(10, 20, 2)                               # longer target: γ = 2
    assert abs(m.average_lagging(d2, 10, 20) - np.mean([d2[i] - i / 2 for i in range(int(np.argmax(d2 >= 10)) + 1)])) < 1e-12
