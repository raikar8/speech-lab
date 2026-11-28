"""
title: Mel filterbank, log-mel and MFCC
week: 2
day: 4
level: medium
time: 45
tags: numpy, features, mel, mfcc
core: yes

* `hz_to_mel(f)` / `mel_to_hz(m)` — HTK formulas `2595·log10(1 + f/700)` and its inverse (work on scalars and arrays).
* `mel_filterbank(n_mels, n_fft, sr, fmin=0, fmax=None)` — `(n_mels, n_fft//2 + 1)` triangular filters: take
  `n_mels + 2` points equally spaced in mel between fmin and fmax (default sr/2), convert to Hz; filter m rises linearly
  from point m to a peak of 1 at point m+1 and falls to 0 at point m+2, evaluated at the bin frequencies `k·sr/n_fft`.
* `log_mel(power_spec, fb, eps=1e-10)` — `log(power_spec @ fb.T + eps)` for a `(frames, bins)` power spectrogram.
* `dct2_ortho(n_out, n_in)` — orthonormal DCT-II matrix `(n_out, n_in)`:
  `M[k, n] = sqrt(2/n_in)·cos(π·k·(2n+1)/(2·n_in))`, with row 0 additionally divided by sqrt(2).
* `mfcc(log_mel_frames, n_mfcc=13)` — `log_mel_frames @ dct2_ortho(n_mfcc, n_mels).T`.
"""

import numpy as np

def hz_to_mel(f):
    raise NotImplementedError  # TODO: implement


def mel_to_hz(m):
    raise NotImplementedError  # TODO: implement


def mel_filterbank(n_mels, n_fft, sr, fmin=0.0, fmax=None):
    raise NotImplementedError  # TODO: implement


def log_mel(power_spec, fb, eps=1e-10):
    raise NotImplementedError  # TODO: implement


def dct2_ortho(n_out, n_in):
    raise NotImplementedError  # TODO: implement


def mfcc(log_mel_frames, n_mfcc=13):
    raise NotImplementedError  # TODO: implement
