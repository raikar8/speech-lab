import pytest

torch = pytest.importorskip("torch")
from helpers import key_of, load  # noqa: E402

m = load(key_of(__file__))


@pytest.mark.parametrize("kernel,dilation", [(3, 1), (5, 2), (1, 1)])
def test_stream_equals_offline(kernel, dilation):
    torch.manual_seed(0)
    layer = m.CausalConv1d(4, 6, kernel, dilation)
    x = torch.randn(2, 4, 57)
    full = layer(x)
    assert full.shape == (2, 6, 57)
    outs, cache, i = [], None, 0
    for n in [1, 5, 13, 2, 20, 16]:
        y, cache = layer.stream(x[..., i:i + n], cache)
        outs.append(y)
        i += n
    torch.testing.assert_close(torch.cat(outs, -1), full)


def test_causality_and_lookahead():
    layer = m.CausalConv1d(1, 1, 5, 1)
    x = torch.zeros(1, 1, 20)
    x2 = x.clone(); x2[..., 15] = 1.0
    d = (layer(x2) - layer(x)).abs()[0, 0]
    assert float(d[:15].max()) == 0.0
    assert m.lookahead_frames(31, 1, False) == 15 and m.lookahead_frames(31, 1, True) == 0
