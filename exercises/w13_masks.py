"""
title: Ideal time-frequency masks (IBM, IRM, PSM, cIRM)
week: 13
day: 1
level: easy
time: 30
tags: numpy, enhancement, masks
core: yes

`S` and `N` are complex STFTs of clean speech and noise (same shape); the mixture is `Y = S + N`.

* `ibm(S, N, lc_db=0.0)` — 1.0 where `10·log10(|S|²/|N|²) > lc_db`, else 0.0 (add 1e-12 to both powers).
* `irm(S, N, beta=0.5)` — `(|S|² / (|S|² + |N|²))**beta` (add 1e-12 in the denominator).
* `psm(S, N, clip=(0, 1))` — `|S|/|Y| · cos(∠S − ∠Y)`, clipped to the range.
* `cirm(S, N)` — `S / Y` (add 1e-12 to Y).
* `apply_mask(M, Y)` — `M · Y`.
"""

import numpy as np

def ibm(S, N, lc_db=0.0):
    raise NotImplementedError  # TODO: implement


def irm(S, N, beta=0.5):
    raise NotImplementedError  # TODO: implement


def psm(S, N, clip=(0, 1)):
    raise NotImplementedError  # TODO: implement


def cirm(S, N):
    raise NotImplementedError  # TODO: implement


def apply_mask(M, Y):
    raise NotImplementedError  # TODO: implement
