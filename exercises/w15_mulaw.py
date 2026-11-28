"""
title: μ-law companding (WaveNet's 256-class output)
week: 15
day: 3
level: easy
time: 20
tags: numpy, tts, quantisation
core: no

* `mulaw_encode(x, mu=255)` — `sign(x)·ln(1 + mu·|x|)/ln(1 + mu)` for x in [−1, 1], then map [−1, 1] to integers
  0..mu with `round((y + 1)/2·mu)`. Return int array.
* `mulaw_decode(q, mu=255)` — inverse: `y = 2·q/mu − 1`, `x = sign(y)·((1 + mu)**|y| − 1)/mu`.
* `linear_encode(x, levels=256)` / `linear_decode(q, levels=256)` — uniform quantisation of [−1, 1] to `levels`
  integers 0..levels−1 and back (same affine mapping as above with `mu` replaced by `levels − 1`).
"""

import numpy as np

def mulaw_encode(x, mu=255):
    raise NotImplementedError  # TODO: implement


def mulaw_decode(q, mu=255):
    raise NotImplementedError  # TODO: implement


def linear_encode(x, levels=256):
    raise NotImplementedError  # TODO: implement


def linear_decode(q, levels=256):
    raise NotImplementedError  # TODO: implement
