import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_lengths():
    assert m.conv_out_len(100, 3, 2) == 49
    assert m.subsampled_len(1000, [(3, 2, 0), (3, 2, 0)]) == 249
    assert m.subsampled_len(3000, [(3, 1, 1), (3, 2, 1)]) == 1500  # Whisper-style


def test_masks():
    M = m.chunk_mask(8, 4)
    assert M[0, 3] and not M[3, 4] and M[5, 7] and M[7, 0]
    np.testing.assert_array_equal(m.causal_mask(5), np.tril(np.ones((5, 5), bool)))
    L = m.chunk_mask(12, 2, left_chunks=1)
    assert L[5, 2] and not L[5, 1]


def test_latency():
    assert m.algorithmic_latency_ms(4, 40) == 60
    assert m.max_lookahead_ms(4, 40, 1) == 160
    assert m.algorithmic_latency_ms(1, 40) == 0
