"""
title: Scoring a VAD — frame metrics, ROC and onset/offset latency
week: 4
day: 1
level: easy
time: 30
tags: numpy, vad, metrics
core: no

* `frame_metrics(pred, truth)` — dict with `miss` (= FN/(FN+TP)), `false_alarm` (= FP/(FP+TN)), `precision`,
  `recall`, `f1`; define each ratio as 0 when its denominator is 0. Arrays may differ in length: truncate to the shorter.
* `roc_points(scores, truth, thresholds)` — for each threshold t (decide speech if score > t) return
  `(false_alarm_rates, hit_rates)` as arrays.
* `segments(decisions)` — list of `(start, end)` frame indices (end exclusive) of runs of True.
* `onset_offset_latency(pred, truth)` — for each true segment, find the first predicted segment that overlaps it; return
  the mean of (pred_start − true_start) and the mean of (pred_end − true_end) over matched segments, in frames, as a
  tuple `(onset, offset)`. If nothing matches, return `(nan, nan)`.
"""

import numpy as np

def frame_metrics(pred, truth):
    raise NotImplementedError  # TODO: implement


def roc_points(scores, truth, thresholds):
    raise NotImplementedError  # TODO: implement


def segments(decisions):
    raise NotImplementedError  # TODO: implement


def onset_offset_latency(pred, truth):
    raise NotImplementedError  # TODO: implement
