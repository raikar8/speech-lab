import numpy as np
from helpers import key_of, load

m = load(key_of(__file__))


def test_basic_segment_and_padding():
    p = [0] * 5 + [0.9] * 6 + [0] * 8
    assert m.segment_offline(p, on=0.5, off=0.35, min_speech=3, min_silence=5, pad=2) == [(3, 13)]


def test_short_blip_dropped_and_gap_merged():
    p = [0, 0.9, 0, 0, 0, 0, 0, 0] + [0.9] * 5 + [0.1, 0.1] + [0.9] * 5 + [0] * 6
    assert m.segment_offline(p, min_speech=3, min_silence=5, pad=0) == [(8, 20)]


def test_hysteresis():
    p = [0.6] * 4 + [0.4] * 10 + [0.0] * 6
    assert m.segment_offline(p, on=0.5, off=0.35, min_speech=3, min_silence=5, pad=0) == [(0, 14)]


def test_streaming_events_are_causal():
    s = m.StreamingSegmenter(min_speech=2, min_silence=3, pad=0)
    out = []
    seq = [0.9, 0.9, 0.9, 0, 0, 0, 0]
    for i, p in enumerate(seq):
        ev = s.push(p)
        if ev:
            out.append((i, ev[0]))
    assert out == [(5, ("segment", 0, 3))]
    assert s.flush() == []


def test_flush_open_segment():
    s = m.StreamingSegmenter(min_speech=2, min_silence=10, pad=1)
    for p in [0, 0.9, 0.9, 0.9, 0.1]:
        assert s.push(p) == []
    assert s.flush() == [("segment", 0, 5)]
