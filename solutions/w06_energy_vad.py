"""
title: Energy + zero-crossing VAD with hangover
week: 6
day: 2
level: easy
time: 35
tags: numpy, vad
core: yes

Frames are `frame` samples long with hop `hop` (only full frames, starting at 0).

* `frame_energy_db(x, frame, hop)` — `10·log10(mean(frame²) + 1e-12)` per frame.
* `zero_crossing_rate(x, frame, hop)` — per frame, the fraction of adjacent sample pairs whose `np.sign` differs
  (divide the count by `frame − 1`).
* `energy_vad(x, frame, hop, margin_db)` — adaptive threshold = 10th percentile of frame energies + margin_db; return
  `(decisions bool array, threshold)`.
* `hangover(decisions, n)` — after every run of True, keep True for `n` more frames (unless already True).
* `vad(x, frame=400, hop=160, margin_db=8.0, zcr_thresh=0.3, hang=5)` — speech if `energy_vad` says so, **or** if the
  frame's ZCR > zcr_thresh and its energy is within 6 dB below the threshold (quiet fricatives); then apply hangover.
"""
import numpy as np


def _frames(x, frame, hop):
    n = 1 + (len(x) - frame) // hop
    return np.asarray(x, float)[np.arange(frame)[None] + hop * np.arange(n)[:, None]]


def frame_energy_db(x, frame, hop):
    return 10 * np.log10(np.mean(_frames(x, frame, hop) ** 2, axis=1) + 1e-12)


def zero_crossing_rate(x, frame, hop):
    F = _frames(x, frame, hop)
    return np.sum(np.sign(F[:, 1:]) != np.sign(F[:, :-1]), axis=1) / (frame - 1)


def energy_vad(x, frame, hop, margin_db):
    e = frame_energy_db(x, frame, hop)
    th = np.percentile(e, 10) + margin_db
    return e > th, th


def hangover(decisions, n):
    out = np.array(decisions, bool)
    count = 0
    for i, d in enumerate(decisions):
        if d:
            count = n
        elif count > 0:
            out[i] = True
            count -= 1
    return out


def vad(x, frame=400, hop=160, margin_db=8.0, zcr_thresh=0.3, hang=5):
    dec, th = energy_vad(x, frame, hop, margin_db)
    e = frame_energy_db(x, frame, hop)
    z = zero_crossing_rate(x, frame, hop)
    return hangover(dec | ((z > zcr_thresh) & (e > th - 6)), hang)
