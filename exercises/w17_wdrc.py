"""
title: Wide-dynamic-range compression — static curve, level detector, gain
week: 17
day: 2
level: medium
time: 40
tags: numpy, hearing-aids, compression, real-time
core: yes

Levels are in dB. A WDRC band applies a gain that depends on its input level.

* `static_curve(lin_db, gain_db, ct, cr)` — output level: `lin + gain` below the compression threshold `ct`,
  `ct + gain + (lin − ct)/cr` at or above it. Works element-wise on arrays.
* `level_detector(power, fs, attack_ms, release_ms)` — one-pole smoother of a power signal with separate coefficients:
  `alpha = exp(−1/(tau·fs))`; when `power[n] > level[n−1]` use the attack alpha, else the release alpha;
  `level[n] = alpha·level[n−1] + (1−alpha)·power[n]`, with `level[−1] = power[0]`. Return the smoothed power.
* `wdrc_gain_db(x, fs, gain_db, ct, cr, attack_ms=5, release_ms=50, offset_db=0)` — input level in dB is
  `10·log10(level + 1e-12) + offset_db` from the detector run on `x²`; return the per-sample gain
  `static_curve(L) − L` in dB.
* `compression_ratio_from_curve(lin_db, out_db)` — estimate CR from two points above the threshold: the input range
  divided by the output range over the **upper half** of the arrays (use the first and last points of that half).
"""

import numpy as np

def static_curve(lin_db, gain_db, ct, cr):
    raise NotImplementedError  # TODO: implement


def level_detector(power, fs, attack_ms, release_ms):
    raise NotImplementedError  # TODO: implement


def wdrc_gain_db(x, fs, gain_db, ct, cr, attack_ms=5, release_ms=50, offset_db=0):
    raise NotImplementedError  # TODO: implement


def compression_ratio_from_curve(lin_db, out_db):
    raise NotImplementedError  # TODO: implement
