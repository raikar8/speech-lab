"""Reference implementations for week 3 (filters, multirate, filterbanks, adaptive filters).

Small, readable NumPy/SciPy code used by the week-3 figures, the filters lab and the solution checks.
"""
from __future__ import annotations

import numpy as np
import scipy.signal as sps

# ------------------------------------------------------------------ biquads (RBJ Audio EQ Cookbook)
RBJ_KINDS = ["peaking", "lowpass", "highpass", "bandpass", "notch", "lowshelf", "highshelf"]


def rbj_biquad(kind: str, f0: float, q: float = 0.707, gain_db: float = 0.0, fs: float = 16000.0):
    """Return (b, a) normalised so a[0] = 1, following R. Bristow-Johnson's Audio EQ Cookbook (W3C note)."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * q)
    if kind == "peaking":
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind == "lowpass":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "highpass":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "bandpass":   # constant 0 dB peak gain
        b = [alpha, 0.0, -alpha]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "notch":
        b = [1.0, -2 * cw, 1.0]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind in ("lowshelf", "highshelf"):
        sq = 2 * np.sqrt(A) * alpha
        if kind == "lowshelf":
            b = [A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sq)]
            a = [(A + 1) + (A - 1) * cw + sq, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq]
        else:
            b = [A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sq)]
            a = [(A + 1) - (A - 1) * cw + sq, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq]
    else:
        raise ValueError(kind)
    b, a = np.array(b, float), np.array(a, float)
    return b / a[0], a / a[0]


def biquad_df2t(b, a, x: np.ndarray) -> np.ndarray:
    """Direct form II transposed, one sample at a time (what runs on a DSP)."""
    y = np.zeros(len(x))
    s1 = s2 = 0.0
    for n, xn in enumerate(x):
        yn = b[0] * xn + s1
        s1 = b[1] * xn - a[1] * yn + s2
        s2 = b[2] * xn - a[2] * yn
        y[n] = yn
    return y


def group_delay_samples(b, a, n: int = 1024, fs: float = 16000.0):
    w, gd = sps.group_delay((b, a), w=n, fs=fs)
    return w, gd


# ------------------------------------------------------------------ multirate
def decimate_naive(x: np.ndarray, M: int, h: np.ndarray | None = None) -> np.ndarray:
    """Filter with h (if given) at the high rate, then keep every M-th sample."""
    if h is not None:
        x = np.convolve(x, h)[:len(x)]
    return x[::M]


def polyphase_decimate(x: np.ndarray, h: np.ndarray, M: int) -> np.ndarray:
    """y[m] = sum_k h[k] x[mM - k], computed with M polyphase sub-filters running at the low rate."""
    n_out = (len(x) + M - 1) // M
    y = np.zeros(n_out)
    for p in range(M):
        hp = h[p::M]
        if len(hp) == 0:
            continue
        # phase-p input: x[mM - p] for m = 0..n_out-1 (zero for negative indices)
        idx = np.arange(n_out) * M - p
        xp = np.where(idx >= 0, x[np.clip(idx, 0, len(x) - 1)], 0.0)
        y += np.convolve(xp, hp)[:n_out]
    return y


def antialias_fir(M: int, taps: int = 97, fs: float = 48000.0, margin: float = 0.9) -> np.ndarray:
    return sps.firwin(taps, margin * fs / (2 * M), fs=fs, window=("kaiser", 8.0))


# ------------------------------------------------------------------ filterbanks
def sym_windows(N: int):
    w = np.sqrt(sps.get_window("hann", N, fftbins=True))
    return w, w.copy()


def asym_windows(N: int, M: int):
    """Low-delay analysis/synthesis pair (after Mauler & Martin): long analysis window of N samples whose last M
    samples fall quickly, and a synthesis window that is non-zero only over the last 2M samples. Hop = M."""
    assert N >= 2 * M
    wa = np.zeros(N)
    rise = N - M
    wa[:rise] = np.sqrt(sps.get_window("hann", 2 * rise, fftbins=True)[:rise])
    wa[rise:] = np.sqrt(sps.get_window("hann", 2 * M, fftbins=True)[M:])
    ws = np.zeros(N)
    h2 = sps.get_window("hann", 2 * M, fftbins=True)
    seg = slice(N - 2 * M, N)
    ws[seg] = h2 / np.maximum(wa[seg], 1e-9)
    return wa, ws


def wola(x: np.ndarray, wa: np.ndarray, ws: np.ndarray, hop: int, gain_fn=None) -> np.ndarray:
    """Analysis-modification-synthesis with windows wa/ws and hop; gain_fn(X) -> X' optional.
    Offline indexing (no added shift), so with an identity gain y ≈ x wherever frames fully overlap."""
    N = len(wa)
    pad = np.r_[np.zeros(N), x, np.zeros(N)]
    y = np.zeros(len(pad))
    for t in range(0, len(pad) - N + 1, hop):
        X = np.fft.rfft(wa * pad[t:t + N])
        if gain_fn is not None:
            X = gain_fn(X)
        y[t:t + N] += ws * np.fft.irfft(X, N)
    norm = np.zeros(len(pad))
    for t in range(0, len(pad) - N + 1, hop):
        norm[t:t + N] += wa * ws
    return y[N:N + len(x)], norm[N:N + len(x)]


def synthesis_latency(ws: np.ndarray) -> int:
    """Algorithmic latency in samples: the support of the synthesis window (the newest frame must be complete)."""
    nz = np.nonzero(np.abs(ws) > 1e-12)[0]
    return int(len(ws) - nz[0])


# ------------------------------------------------------------------ adaptive filters
def system_id(x: np.ndarray, h: np.ndarray, method: str = "nlms", mu: float = 0.5, lam: float = 0.999,
              noise_db: float = -40.0, seed: int = 0, delta: float = 1e-2):
    """Identify FIR h from input x with LMS / NLMS / RLS. Returns (misalignment_db per sample, w_final)."""
    rng = np.random.default_rng(seed)
    L = len(h)
    d = np.convolve(x, h)[:len(x)]
    d = d + 10 ** (noise_db / 20) * np.std(d) * rng.standard_normal(len(d))
    w = np.zeros(L)
    buf = np.zeros(L)
    P = np.eye(L) / delta
    hn = np.sum(h ** 2)
    mis = np.zeros(len(x))
    for n in range(len(x)):
        buf = np.roll(buf, 1)
        buf[0] = x[n]
        e = d[n] - w @ buf
        if method == "lms":
            w = w + mu * e * buf
        elif method == "nlms":
            w = w + mu * e * buf / (1e-6 + buf @ buf)
        elif method == "rls":
            Pb = P @ buf
            k = Pb / (lam + buf @ Pb)
            w = w + k * e
            P = (P - np.outer(k, Pb)) / lam
        else:
            raise ValueError(method)
        mis[n] = np.sum((h - w) ** 2) / hn
    return 10 * np.log10(mis + 1e-12), w


def ar1_noise(n: int, rho: float = 0.9, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = sps.lfilter([np.sqrt(1 - rho ** 2)], [1, -rho], rng.standard_normal(n))
    return x / np.std(x)


def demo_echo_path(L: int = 64, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h = rng.standard_normal(L) * np.exp(-np.arange(L) / (L / 5))
    h[:3] = 0
    return h / np.linalg.norm(h)
