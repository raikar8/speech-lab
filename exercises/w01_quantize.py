"""
title: Quantisation, dBFS and the 6 dB-per-bit rule
week: 1
day: 4
level: easy
time: 25
tags: numpy, quantisation, decibel
core: no

* `quantize(x, bits)` — round a float signal in [−1, 1) to a uniform mid-tread grid with step `2 / 2**bits`, then clip
  to the representable range `[−1, 1 − step]`. Return floats.
* `snr_db(ref, est)` — `10·log10(Σ ref² / Σ (est − ref)²)`.
* `dbfs(x)` — RMS level in dB relative to full scale: `20·log10(rms(x) + 1e-20)`, where rms is the root mean square
  (a full-scale square wave is 0 dBFS, a full-scale sine about −3 dBFS).
* `bits_needed(snr_target_db)` — smallest integer number of bits whose rule-of-thumb SNR `6.02·b + 1.76` reaches the
  target.
"""

import numpy as np

def quantize(x, bits):
    raise NotImplementedError  # TODO: implement


def snr_db(ref, est):
    raise NotImplementedError  # TODO: implement


def dbfs(x):
    raise NotImplementedError  # TODO: implement


def bits_needed(snr_target_db):
    raise NotImplementedError  # TODO: implement
