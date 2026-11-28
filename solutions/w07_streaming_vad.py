"""
title: A streaming VAD state machine (hysteresis, min durations, padding, pre-roll)
week: 7
day: 2
level: medium
time: 50
tags: python, vad, streaming, real-time
core: yes

Implement `class StreamingSegmenter(on=0.5, off=0.35, min_speech=3, min_silence=5, pad=2)` that consumes one speech
probability per frame via `push(p) -> list[tuple]` and returns events as they become final:

* While idle: when `p >= on`, start a candidate segment at the current frame index.
* While in a segment: count consecutive frames with `p < off`; when the count reaches `min_silence`, the segment ends
  at the first of those low frames (end exclusive). If its length (end − start) ≥ `min_speech`, emit
  `("segment", max(0, start − pad), end + pad)`; otherwise drop it. Return to idle.
* A frame with `p >= off` while in a segment resets the low-frame counter.
* `flush()` — end of stream: if a segment is open and its length (frames seen − start, minus trailing low frames)
  ≥ min_speech, return `[("segment", max(0, start − pad), end + pad)]` where end is the frame after the last frame
  with `p >= off`; otherwise `[]`.

Frame indices count from 0 across all `push` calls. Processing must be O(1) per frame (no storing the whole history).
Also implement `segment_offline(probs, **kw)` that runs the segmenter over a list and returns all segments as
`(start, end)` tuples (pushes then flush) — streaming and offline must agree.
"""


class StreamingSegmenter:
    def __init__(self, on=0.5, off=0.35, min_speech=3, min_silence=5, pad=2):
        self.on, self.off = on, off
        self.min_speech, self.min_silence, self.pad = min_speech, min_silence, pad
        self.t = 0
        self.start = None
        self.low = 0
        self.last_high = None

    def _emit(self, end):
        if end - self.start >= self.min_speech:
            return [("segment", max(0, self.start - self.pad), end + self.pad)]
        return []

    def push(self, p):
        out = []
        if self.start is None:
            if p >= self.on:
                self.start, self.low, self.last_high = self.t, 0, self.t
        else:
            if p < self.off:
                self.low += 1
                if self.low >= self.min_silence:
                    out = self._emit(self.t - self.low + 1)
                    self.start = None
            else:
                self.low = 0
                self.last_high = self.t
        self.t += 1
        return out

    def flush(self):
        if self.start is None:
            return []
        out = self._emit(self.last_high + 1)
        self.start = None
        return out


def segment_offline(probs, **kw):
    s = StreamingSegmenter(**kw)
    ev = []
    for p in probs:
        ev += s.push(p)
    ev += s.flush()
    return [(a, b) for _, a, b in ev]
