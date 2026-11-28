import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_fifo_with_wraparound():
    rb = m.RingBuffer(8)
    assert rb.write(np.arange(6)) == 6
    assert rb.read(4).tolist() == [0, 1, 2, 3]
    assert rb.write(np.arange(6, 12)) == 6
    assert rb.available() == 8 and rb.space() == 0
    assert rb.peek(3).tolist() == [4, 5, 6]
    assert rb.read(100).tolist() == list(range(4, 12))


def test_overrun_counts_drops_and_storage_fixed():
    rb = m.RingBuffer(5)
    buf_id = id(rb.buf)
    assert rb.write(np.ones(7)) == 5 and rb.dropped == 2
    rb.read(2); rb.write(np.ones(3))
    assert rb.dropped == 3 and id(rb.buf) == buf_id and rb.buf.shape == (5,)


def test_random_stream_matches():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    rb, out, i = m.RingBuffer(64), [], 0
    while i < len(x) or rb.available():
        n = int(rng.integers(1, 40))
        i += rb.write(x[i:i + n])
        out.append(rb.read(int(rng.integers(1, 40))))
    np.testing.assert_array_equal(np.concatenate(out), x)
