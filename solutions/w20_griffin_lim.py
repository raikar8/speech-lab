"""
title: Griffin–Lim phase reconstruction
week: 20
day: 3
level: medium
time: 40
tags: numpy, tts, vocoder, stft
core: yes

Use the provided `stft`/`istft` helpers (periodic Hann, hop = n_fft/4, centred) — they are given.

* `griffin_lim(mag, n_iter=32, n_fft=512, hop=128, length=None, seed=0)` — start from uniformly random phases
  `exp(j·2π·U[0,1))` (drawn with `np.random.default_rng(seed)`), then repeat n_iter times: `x = istft(mag·phase)`,
  `phase = exp(j·angle(stft(x)))` (crop/pad the STFT to mag's number of frames). Return the final `istft(mag·phase)`.
* `spectral_convergence(mag, x, n_fft=512, hop=128)` — `‖|stft(x)| − mag‖_F / ‖mag‖_F` (crop frames to match).

Spectral convergence must decrease (non-strictly) as iterations increase.
"""
import numpy as np


# given
def _win(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


# given
def stft(x, n_fft=512, hop=128):
    x = np.pad(x, n_fft // 2)
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None] + hop * np.arange(n)[:, None]
    return np.fft.rfft(x[idx] * _win(n_fft), axis=1)


# given
def istft(X, n_fft=512, hop=128, length=None):
    w = _win(n_fft)
    fr = np.fft.irfft(X, n_fft, axis=1) * w
    n = n_fft + hop * (len(X) - 1)
    y, nm = np.zeros(n), np.zeros(n)
    for i, f in enumerate(fr):
        y[i * hop:i * hop + n_fft] += f
        nm[i * hop:i * hop + n_fft] += w ** 2
    y = (y / np.maximum(nm, 1e-8))[n_fft // 2:]
    if length is not None:
        y = np.pad(y, (0, max(0, length - len(y))))[:length]
    return y


def _match(X, n):
    return X[:n] if len(X) >= n else np.pad(X, ((0, n - len(X)), (0, 0)))


def griffin_lim(mag, n_iter=32, n_fft=512, hop=128, length=None, seed=0):
    rng = np.random.default_rng(seed)
    phase = np.exp(2j * np.pi * rng.random(mag.shape))
    for _ in range(n_iter):
        x = istft(mag * phase, n_fft, hop, length)
        phase = np.exp(1j * np.angle(_match(stft(x, n_fft, hop), len(mag))))
    return istft(mag * phase, n_fft, hop, length)


def spectral_convergence(mag, x, n_fft=512, hop=128):
    M = np.abs(_match(stft(x, n_fft, hop), len(mag)))
    return float(np.linalg.norm(M - mag) / np.linalg.norm(mag))
