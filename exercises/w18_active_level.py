"""
title: Active speech level — a simplified ITU-T P.56 (method B)
week: 18
day: 1
level: medium
time: 45
tags: numpy, telephonometry, levels, p56
core: no

Test signals must be normalised by their *active* level, not plain RMS (which depends on how much silence there is).
This exercise follows the structure of P.56 method B in simplified form (the official reference code is in ITU-T
G.191's software tool library):

* `envelope(x, fs, tau=0.03)` — rectify `|x|` and smooth it twice with the one-pole filter
  `y[n] = g·y[n−1] + (1−g)·u[n]`, `g = exp(−1/(tau·fs))` (use `scipy.signal.lfilter`).
* `activity(env, thr, hang)` — boolean array: True where `env >= thr`, then extended forward by `hang` samples (each
  active sample also makes the next `hang` samples active).
* `active_level(x, fs, margin_db=15.9, hangover=0.2)` — for thresholds `c` from 0 dB down to −100 dB in 0.5 dB steps
  (`thr = 10**(c/20)`): compute the activity `a` (with hangover) and the active level `A = 10·log10(Σx² / Σa)` (dB re.
  full-scale RMS). Stop at the first threshold where `A − c >= margin_db` and return `(A, mean(a))` for that threshold.
  Skip thresholds with no active samples.
* `normalize(x, fs, target_db=-26)` — scale `x` so its active level equals `target_db`.
"""

import numpy as np

import scipy.signal as sps

def envelope(x, fs, tau=0.03):
    raise NotImplementedError  # TODO: implement


def activity(env, thr, hang):
    raise NotImplementedError  # TODO: implement


def active_level(x, fs, margin_db=15.9, hangover=0.2):
    raise NotImplementedError  # TODO: implement


def normalize(x, fs, target_db=-26):
    raise NotImplementedError  # TODO: implement
