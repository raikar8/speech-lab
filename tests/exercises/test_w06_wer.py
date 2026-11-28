from helpers import key_of, load

m = load(key_of(__file__))


def test_normalize():
    assert m.normalize("  Hello,   World!  It's 5pm.") == "hello world it's 5pm"


def test_align_counts():
    s, d, i, ops = m.align("a b c d".split(), "a x c d e".split())
    assert (s, d, i) == (1, 0, 1)
    assert ops[1] == ("S", "b", "x") and ops[-1] == ("I", "", "e")
    s, d, i, _ = m.align("a b c".split(), "a c".split())
    assert (s, d, i) == (0, 1, 0)


def test_wer_cer():
    assert m.wer("Turn on the lights.", "turn on the light") == 0.25
    assert m.wer("a", "b c d") == 3.0
    assert abs(m.cer("kitchen", "kitten") - 2 / 7) < 1e-12
