"""Small phonetics helpers used by the week-5 lab: f0 tracking, spectral moments, VOT estimation."""
from __future__ import annotations

import numpy as np

from . import signals as S


def f0_track(x: np.ndarray, sr: int = S.SR, frame: int = 640, hop: int = 160, fmin: float = 60.0,
             fmax: float = 400.0, vthresh: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    """Normalised-autocorrelation pitch per frame. Returns (times, f0) with NaN for unvoiced frames."""
    F = S.frame_signal(x, frame, hop)
    lo, hi = int(sr / fmax), int(sr / fmin)
    f0 = np.full(len(F), np.nan)
    for i, fr in enumerate(F):
        fr = fr - fr.mean()
        e = fr @ fr
        if e < 1e-6:
            continue
        r = np.correlate(fr, fr, "full")[frame - 1:]
        norm = np.sqrt(e * np.cumsum(fr[::-1] ** 2)[::-1] + 1e-12)
        rn = r / norm
        lag = lo + int(np.argmax(rn[lo:hi]))
        if rn[lag] > vthresh:
            f0[i] = sr / lag
    return (np.arange(len(F)) * hop + frame / 2) / sr, f0


def spectral_centroid(x: np.ndarray, sr: int = S.SR) -> float:
    P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float((f * P).sum() / (P.sum() + 1e-12))


def semitones(f0: np.ndarray, ref: float | None = None) -> np.ndarray:
    ref = ref or float(np.nanmedian(f0))
    return 12 * np.log2(f0 / ref)
