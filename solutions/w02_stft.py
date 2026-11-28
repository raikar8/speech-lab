"""
title: STFT and inverse STFT with overlap-add
week: 2
day: 2
level: medium
time: 45
tags: numpy, stft, streaming
core: yes

* `frame(x, n_fft, hop)` — `(n_frames, n_fft)` array of frames starting at 0, hop, 2·hop…; only full frames
  (`n_frames = 1 + (len(x) − n_fft) // hop`).
* `stft(x, n_fft, hop)` — periodic Hann window (`0.5 − 0.5·cos(2πn/N)`, n = 0..N−1), no centring/padding, return the
  complex `rfft` of every windowed frame: `(n_frames, n_fft//2 + 1)`.
* `istft(X, n_fft, hop, length)` — inverse by weighted overlap-add: irfft each frame, multiply by the same window,
  add at its position, and divide by the summed squared window (where it is > 1e-8). Return `length` samples.

With a periodic Hann window and hop ≤ n_fft/2, `istft(stft(x))` must reproduce x everywhere except within the first and
last `n_fft − hop` samples (where the window sum is incomplete).
"""
import numpy as np


def hann(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def frame(x, n_fft, hop):
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    return np.asarray(x)[idx]


def stft(x, n_fft, hop):
    return np.fft.rfft(frame(x, n_fft, hop) * hann(n_fft), axis=1)


def istft(X, n_fft, hop, length):
    w = hann(n_fft)
    frames = np.fft.irfft(X, n_fft, axis=1) * w
    total = n_fft + hop * (len(X) - 1)
    y, norm = np.zeros(max(total, length)), np.zeros(max(total, length))
    for i, f in enumerate(frames):
        y[i * hop:i * hop + n_fft] += f
        norm[i * hop:i * hop + n_fft] += w ** 2
    nz = norm > 1e-8
    y[nz] /= norm[nz]
    return y[:length]
