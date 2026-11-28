"""
title: Prosody features — semitones, declination and question detection
week: 5
day: 5
level: easy
time: 30
tags: numpy, prosody, f0, turn-taking
core: no

`f0` arrays are per-frame pitch values in Hz with `np.nan` for unvoiced frames; `hop_s` is the frame hop in seconds.

* `to_semitones(f0, ref=None)` — `12·log2(f0/ref)`; `ref` defaults to the median of the voiced frames. NaN stays NaN.
* `declination(f0, hop_s)` — least-squares slope of the semitone contour against time (seconds), over voiced frames
  only, in semitones per second.
* `final_rise(f0, hop_s, tail_s=0.3)` — mean semitone value over the voiced frames in the last `tail_s` seconds minus
  the mean over all voiced frames before that tail.
* `is_question(f0, hop_s, thresh=2.0)` — True when `final_rise > thresh` semitones (a crude yes/no-question cue).
"""
import numpy as np


def to_semitones(f0, ref=None):
    f0 = np.asarray(f0, float)
    if ref is None:
        ref = np.nanmedian(f0)
    return 12 * np.log2(f0 / ref)


def declination(f0, hop_s):
    st = to_semitones(f0)
    t = np.arange(len(st)) * hop_s
    v = ~np.isnan(st)
    return float(np.polyfit(t[v], st[v], 1)[0])


def final_rise(f0, hop_s, tail_s=0.3):
    st = to_semitones(f0)
    n_tail = int(round(tail_s / hop_s))
    head, tail = st[:-n_tail], st[-n_tail:]
    return float(np.nanmean(tail) - np.nanmean(head))


def is_question(f0, hop_s, thresh=2.0):
    return final_rise(f0, hop_s) > thresh
