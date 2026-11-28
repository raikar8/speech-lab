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
    return 2595.0 * np.log10(1.0 + np.asarray(f, float) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m, float) / 2595.0) - 1.0)


def mel_filterbank(n_mels, n_fft, sr, fmin=0.0, fmax=None):
    fmax = sr / 2 if fmax is None else fmax
    pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    f = np.arange(n_fft // 2 + 1) * sr / n_fft
    fb = np.zeros((n_mels, len(f)))
    for m in range(n_mels):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        up = (f - lo) / (c - lo)
        down = (hi - f) / (hi - c)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


def log_mel(power_spec, fb, eps=1e-10):
    return np.log(np.asarray(power_spec) @ fb.T + eps)


def dct2_ortho(n_out, n_in):
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    M = np.sqrt(2.0 / n_in) * np.cos(np.pi * k * (2 * n + 1) / (2 * n_in))
    M[0] /= np.sqrt(2.0)
    return M


def mfcc(log_mel_frames, n_mfcc=13):
    return np.asarray(log_mel_frames) @ dct2_ortho(n_mfcc, np.shape(log_mel_frames)[1]).T
