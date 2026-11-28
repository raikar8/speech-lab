"""
title: Feedback stability — comb filters, loop gain and maximum stable gain
week: 17
day: 4
level: medium
time: 40
tags: numpy, hearing-aids, feedback, stability, icc
core: yes

* `comb_db(f, delay_s, gain_db)` — magnitude in dB of `1 + g·exp(−j2πf·delay)` with `g = 10**(gain_db/20)`
  (direct sound + delayed aided sound in an open fit).
* `comb_notches(delay_s, fmax)` — the notch frequencies `(2k+1)/(2·delay)` that are ≤ `fmax`, ascending.
* `msg_db(h_fb, n_fft=1024)` — maximum stable gain of a flat-gain aid with feedback impulse response `h_fb`:
  `min over frequency of −20·log10|H_fb(f)|`, with `H_fb = np.fft.rfft(h_fb, n_fft)`.
* `is_stable(gain_db, h_fb, n_fft=1024)` — True when the loop gain `gain_db + 20·log10|H_fb|` is below 0 dB at every
  rfft frequency (a conservative test that ignores phase).
* `added_stable_gain(h_fb, h_est, n_fft=1024)` — how many dB of MSG an adaptive canceller with estimate `h_est`
  buys: `msg_db(h_fb − h_est) − msg_db(h_fb)` (pad the shorter filter with zeros).
"""
import numpy as np


def comb_db(f, delay_s, gain_db):
    g = 10 ** (gain_db / 20)
    return 20 * np.log10(np.abs(1 + g * np.exp(-2j * np.pi * np.asarray(f, float) * delay_s)) + 1e-12)


def comb_notches(delay_s, fmax):
    out = []
    k = 0
    while (2 * k + 1) / (2 * delay_s) <= fmax:
        out.append((2 * k + 1) / (2 * delay_s))
        k += 1
    return np.array(out)


def msg_db(h_fb, n_fft=1024):
    H = np.abs(np.fft.rfft(np.asarray(h_fb, float), n_fft))
    return float(np.min(-20 * np.log10(H + 1e-15)))


def is_stable(gain_db, h_fb, n_fft=1024):
    H = np.abs(np.fft.rfft(np.asarray(h_fb, float), n_fft))
    return bool(np.all(gain_db + 20 * np.log10(H + 1e-15) < 0))


def added_stable_gain(h_fb, h_est, n_fft=1024):
    n = max(len(h_fb), len(h_est))
    a = np.r_[h_fb, np.zeros(n - len(h_fb))]
    b = np.r_[h_est, np.zeros(n - len(h_est))]
    return msg_db(a - b, n_fft) - msg_db(a, n_fft)
