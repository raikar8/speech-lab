"""
title: Scoring a VAD — frame metrics, ROC and onset/offset latency
week: 6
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
    n = min(len(pred), len(truth))
    p, t = np.asarray(pred[:n], bool), np.asarray(truth[:n], bool)
    tp, fp, fn, tn = np.sum(p & t), np.sum(p & ~t), np.sum(~p & t), np.sum(~p & ~t)
    div = lambda a, b: float(a / b) if b else 0.0
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return {"miss": div(fn, fn + tp), "false_alarm": div(fp, fp + tn), "precision": prec, "recall": rec,
            "f1": div(2 * tp, 2 * tp + fp + fn)}


def roc_points(scores, truth, thresholds):
    s, t = np.asarray(scores), np.asarray(truth, bool)
    fa = np.array([np.mean(s[~t] > th) for th in thresholds])
    hit = np.array([np.mean(s[t] > th) for th in thresholds])
    return fa, hit


def segments(decisions):
    d = np.r_[False, np.asarray(decisions, bool), False]
    edges = np.flatnonzero(d[1:] != d[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def onset_offset_latency(pred, truth):
    ps, ts = segments(pred), segments(truth)
    on, off = [], []
    for a, b in ts:
        m = next(((c, d) for c, d in ps if c < b and d > a), None)
        if m:
            on.append(m[0] - a)
            off.append(m[1] - b)
    if not on:
        return float("nan"), float("nan")
    return float(np.mean(on)), float(np.mean(off))
