import pytest

torch = pytest.importorskip("torch")
from helpers import key_of, load  # noqa: E402

m = load(key_of(__file__))


def test_shapes_and_range():
    net = m.MaskNet(32, 48, 2)
    g, h = net(torch.randn(3, 50, 32))
    assert g.shape == (3, 50, 32) and h.shape == (2, 3, 48)
    assert float(g.min()) > 0 and float(g.max()) < 1


def test_streaming_equals_offline():
    torch.manual_seed(0)
    net = m.MaskNet(16, 24, 2).eval()
    x = torch.randn(2, 40, 16)
    with torch.no_grad():
        full, _ = net(x)
        h, outs = None, []
        for t in range(40):
            g, h = net.step(x[:, t], h)
            outs.append(g)
    torch.testing.assert_close(torch.stack(outs, 1), full, atol=1e-6, rtol=1e-5)


def test_cost_and_loss():
    net = m.MaskNet(32, 64, 2)
    assert m.count_params(net) == sum(p.numel() for p in net.parameters())
    assert m.macs_per_frame(32, 64, 2) == 3 * (32 * 64 + 64 * 64) + 3 * (64 * 64 + 64 * 64) + 64 * 32
    ref = torch.randn(2, 1000)
    assert float(m.si_sdr_loss(ref * 2, ref)) < -60
    assert float(m.si_sdr_loss(ref + torch.randn(2, 1000), ref)) > -5
