"""
title: Diarization error rate with optimal speaker mapping
week: 12
day: 3
level: medium
time: 40
tags: numpy, diarization, metrics, hungarian
core: no

Work at frame level (no collar). `ref` and `hyp` are integer arrays of equal length with one label per frame:
`-1` = non-speech, otherwise a speaker id (ids are arbitrary and unrelated between ref and hyp). Single speaker per frame.

* `confusion_matrix(ref, hyp)` — `(R, H, matrix)` where R and H are sorted lists of the speaker ids in ref and hyp and
  `matrix[i, j]` counts frames where ref is `R[i]` and hyp is `H[j]`.
* `best_mapping(ref, hyp)` — dict hyp_id → ref_id maximising total matched frames (one-to-one; use
  `scipy.optimize.linear_sum_assignment`; unmatched hyp speakers are left out).
* `der(ref, hyp)` — `(false_alarm + missed + confusion) / total_ref_speech_frames` where false alarm = hyp speech in ref
  non-speech, missed = ref speech where hyp is non-speech, confusion = both speech but `mapping.get(hyp) != ref`.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def confusion_matrix(ref, hyp):
    ref, hyp = np.asarray(ref), np.asarray(hyp)
    R = sorted(set(ref[ref >= 0].tolist()))
    H = sorted(set(hyp[hyp >= 0].tolist()))
    M = np.zeros((len(R), len(H)), int)
    for i, r in enumerate(R):
        for j, h in enumerate(H):
            M[i, j] = np.sum((ref == r) & (hyp == h))
    return R, H, M


def best_mapping(ref, hyp):
    R, H, M = confusion_matrix(ref, hyp)
    if not R or not H:
        return {}
    ri, hj = linear_sum_assignment(-M)
    return {H[j]: R[i] for i, j in zip(ri, hj)}


def der(ref, hyp):
    ref, hyp = np.asarray(ref), np.asarray(hyp)
    mp = best_mapping(ref, hyp)
    fa = np.sum((ref < 0) & (hyp >= 0))
    miss = np.sum((ref >= 0) & (hyp < 0))
    both = (ref >= 0) & (hyp >= 0)
    conf = sum(1 for r, h in zip(ref[both], hyp[both]) if mp.get(int(h)) != int(r))
    return float((fa + miss + conf) / max(1, np.sum(ref >= 0)))
