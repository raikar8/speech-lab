"""
title: Enhancement metrics — SNR, segmental SNR and SI-SDR
week: 13
day: 5
level: easy
time: 30
tags: numpy, metrics, enhancement
core: yes

* `snr(ref, est)` — `10·log10(Σref² / Σ(est − ref)²)`.
* `seg_snr(ref, est, frame=512, lo=-10, hi=35)` — mean over non-overlapping full frames of the per-frame SNR, each
  clipped to [lo, hi] (add 1e-20 to the error energy and inside the log).
* `si_sdr(ref, est)` — zero-mean both signals; project: `alpha = <est, ref>/<ref, ref>`, target `t = alpha·ref`,
  noise `e = est − t`; return `10·log10(Σt²/Σe²)`.
* `improvement(ref, noisy, enhanced, metric)` — `metric(ref, enhanced) − metric(ref, noisy)`.

SI-SDR must be invariant to rescaling `est`; SNR is not (tests check).
"""

import numpy as np

def snr(ref, est):
    raise NotImplementedError  # TODO: implement


def seg_snr(ref, est, frame=512, lo=-10, hi=35):
    raise NotImplementedError  # TODO: implement


def si_sdr(ref, est):
    raise NotImplementedError  # TODO: implement


def improvement(ref, noisy, enhanced, metric):
    raise NotImplementedError  # TODO: implement
