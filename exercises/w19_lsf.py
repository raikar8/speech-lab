"""
title: Line spectral frequencies — LPC ↔ LSF conversion and quantisation
week: 19
day: 2
level: hard
time: 60
tags: numpy, coding, lpc, lsf, celp
core: yes

`a` is an LPC polynomial `[1, a1, …, ap]` (p even) of a **stable** filter `1/A(z)`.

* `lpc_to_lsf(a)` — form `P(z) = A(z) + z^-(p+1) A(z^-1)` and `Q(z) = A(z) − z^-(p+1) A(z^-1)` as coefficient arrays
  of length p+2 (`ext = [a, 0]`; `P = ext + ext[::-1]`, `Q = ext − ext[::-1]`), find their roots with `np.roots`,
  keep the angles strictly between 0 and π (drop the trivial roots at z = −1 and z = +1) and return all p of them
  sorted ascending (radians).
* `lsf_to_lpc(lsf)` — rebuild `A(z)`: P's roots are the odd-indexed LSFs `lsf[0], lsf[2], …` plus z = −1, Q's are
  `lsf[1], lsf[3], …` plus z = +1. Multiply second-order factors `[1, −2cos ω, 1]`, then `(1 + z^-1)` into P and
  `(1 − z^-1)` into Q, and return `((P + Q)/2)[:p+1]`.
* `is_stable(a)` — all roots of `A(z)` strictly inside the unit circle.
* `spectral_distortion(a1, a2, n=512)` — RMS (over `n` frequencies from `scipy.signal.freqz`) of the difference of
  the two log spectra `20·log10|1/A|`, in dB.
"""

import numpy as np

import scipy.signal as sps

def lpc_to_lsf(a):
    raise NotImplementedError  # TODO: implement


def lsf_to_lpc(lsf):
    raise NotImplementedError  # TODO: implement


def is_stable(a):
    raise NotImplementedError  # TODO: implement


def spectral_distortion(a1, a2, n=512):
    raise NotImplementedError  # TODO: implement
