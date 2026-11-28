import numpy as np
from scipy import signal as sps
from helpers import key_of, load

m = load(key_of(__file__))


def test_streaming_fir_equals_offline():
    rng = np.random.default_rng(0)
    x, h = rng.normal(size=3000), rng.normal(size=31)
    f = m.StreamingFIR(h)
    sizes = rng.integers(1, 200, 100)
    out, i = [], 0
    for n in sizes:
        out.append(f.process(x[i:i + n])); i += n
        if i >= len(x):
            break
    np.testing.assert_allclose(np.concatenate(out)[:len(x)], sps.lfilter(h, [1], x)[:min(i, len(x))], atol=1e-10)


def test_block_processor_bursts():
    rng = np.random.default_rng(1)
    x, h = rng.normal(size=4800), rng.normal(size=16)
    fir = m.StreamingFIR(h)
    proc = m.BlockProcessor(160, fir.process)
    y = m.run_in_bursts(x, [1, 7, 192, 333, 160, 5], proc)
    assert len(y) == 4800 // 160 * 160 and proc.latency_samples == 159
    np.testing.assert_allclose(y, sps.lfilter(h, [1], x)[:len(y)], atol=1e-10)
    assert len(m.BlockProcessor(160, lambda b: b).push(np.zeros(100))) == 0
