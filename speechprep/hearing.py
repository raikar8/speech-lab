"""Week 17 reference code: hearing-loss simulation, prescription gain, WDRC, comb filtering, feedback, directionality.

Levels: the simulator treats digital full scale as 100 dB SPL (so an RMS of 0.01 ≈ 60 dB SPL), a common convention
for simple simulations — real devices are calibrated per microphone.
"""
from __future__ import annotations

import numpy as np
import scipy.signal as sps

from . import signals as S

FS = S.SR
AUDIO_FREQS = np.array([250, 500, 1000, 2000, 4000, 8000])
PRESETS = {
    "normal": [10, 10, 10, 10, 10, 15],
    "mild sloping (age-related)": [15, 20, 25, 35, 45, 55],
    "moderate sloping": [25, 30, 40, 55, 65, 70],
    "noise-induced notch": [10, 10, 15, 30, 60, 35],
    "moderate flat": [45, 45, 50, 50, 55, 55],
    "severe sloping": [45, 55, 65, 75, 85, 90],
}
DB_FS_TO_SPL = 100.0     # 0 dBFS (RMS of a full-scale sine ≈ −3 dBFS) ↔ 100 dB SPL in these simulations


def band_edges(n_bands: int = 12, fmin: float = 125.0, fmax: float = 7800.0) -> np.ndarray:
    return np.geomspace(fmin, fmax, n_bands + 1)


def interp_audiogram(hl: list[float], freqs: np.ndarray) -> np.ndarray:
    return np.interp(np.log(freqs), np.log(AUDIO_FREQS), hl)


def _bands(x: np.ndarray, edges: np.ndarray):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sos = sps.butter(3, [lo, min(hi, FS / 2 * 0.99)], "bandpass", fs=FS, output="sos")
        out.append(sps.sosfiltfilt(sos, x))
    return out


def envelope_db(x: np.ndarray, tau_a: float = 0.005, tau_r: float = 0.05, block: int = 16) -> np.ndarray:
    """Attack/release level detector on x², in dB SPL (with the module's calibration). Runs at the block rate
    (16 samples = 1 ms at 16 kHz, like a real aid's control loop) and holds the value within each block."""
    n = len(x)
    nb = -(-n // block)
    p = np.zeros(nb * block)
    p[:n] = np.asarray(x, float) ** 2
    pb = p.reshape(nb, block).mean(1)
    fs_b = FS / block
    aa, ar = np.exp(-1 / (tau_a * fs_b)), np.exp(-1 / (tau_r * fs_b))
    lev = np.zeros(nb)
    l = 1e-10
    for i, v in enumerate(pb):
        a = aa if v > l else ar
        l = a * l + (1 - a) * v
        lev[i] = l
    return (10 * np.log10(np.repeat(lev, block)[:n] + 1e-12) + DB_FS_TO_SPL)


def simulate_loss(x: np.ndarray, hl: list[float], n_bands: int = 12, smear: float = 0.0) -> np.ndarray:
    """Crude hearing-loss simulator: per band, attenuate by the threshold shift with recruitment (levels near
    threshold attenuated fully, loud levels ~unchanged at 100 dB SPL), plus optional spectral smearing."""
    edges = band_edges(n_bands)
    cf = np.sqrt(edges[:-1] * edges[1:])
    shift = interp_audiogram(hl, cf)
    bands = _bands(x, edges)
    out = np.zeros_like(x)
    for b, sh in zip(bands, shift):
        if sh <= 0:
            out += b
            continue
        lev = np.maximum(envelope_db(b, 0.005, 0.02), 0)
        # recruitment: the impaired range [T+sh, 100] maps onto the normal range [T, 100] (expansion)
        T = 20.0
        span = max(100.0 - T, 1.0)
        att = sh * np.clip((100.0 - lev) / span, 0, 1)
        out += b * 10 ** (-att / 20)
    if smear > 0:
        X = S.stft(out, 512, 128)
        k = max(1, int(smear))
        ker = np.hanning(2 * k + 1)
        ker /= ker.sum()
        mag = np.array([np.convolve(np.abs(fr), ker, "same") for fr in X])
        out = S.istft(mag * np.exp(1j * np.angle(X)), 512, 128, length=len(out))
    return out


def half_gain(hl: list[float]) -> np.ndarray:
    return 0.5 * np.asarray(hl, float)


def wdrc_static(lin_db: np.ndarray, gain_db: float, ct: float, cr: float) -> np.ndarray:
    """Output level (dB) for input level (dB): linear gain below CT, slope 1/CR above."""
    lin_db = np.asarray(lin_db, float)
    return np.where(lin_db < ct, lin_db + gain_db, ct + gain_db + (lin_db - ct) / cr)


def hearing_aid(x: np.ndarray, hl: list[float], n_bands: int = 12, ct: float = 45.0, cr: float = 2.0,
                tau_a: float = 0.005, tau_r: float = 0.08, mpo_db: float = 105.0, gain_scale: float = 1.0):
    """Multiband WDRC aid: per band, gain = prescription gain at 65 dB SPL input, compressed above CT."""
    edges = band_edges(n_bands)
    cf = np.sqrt(edges[:-1] * edges[1:])
    g65 = gain_scale * half_gain(interp_audiogram(hl, cf)) * 1.2       # a little more than half-gain at 65 dB
    bands = _bands(x, edges)
    out = np.zeros_like(x)
    for b, g in zip(bands, g65):
        # choose the linear gain so the static curve passes through (65, 65 + g)
        g_lin = g + (65 - ct) * (1 - 1 / cr)
        lev = envelope_db(b, tau_a, tau_r)
        gdb = wdrc_static(lev, g_lin, ct, cr) - lev
        out += b * 10 ** (gdb / 20)
    lev = envelope_db(out, 0.001, 0.05)
    over = np.maximum(lev - mpo_db, 0)
    return out * 10 ** (-over * 0.9 / 20)


def comb_response(delay_ms: float, gain_db: float, f: np.ndarray) -> np.ndarray:
    g = 10 ** (gain_db / 20)
    return 20 * np.log10(np.abs(1 + g * np.exp(-2j * np.pi * f * delay_ms / 1000)) + 1e-12)


def feedback_path(n: int = 64, seed: int = 2, att_db: float = 25.0) -> np.ndarray:
    """A plausible receiver→microphone impulse response: a delayed, band-pass-coloured decaying response, peak
    sensitivity around 2–5 kHz, overall attenuation `att_db` at its peak."""
    rng = np.random.default_rng(seed)
    h = rng.standard_normal(n) * np.exp(-np.arange(n) / 8.0)
    h[:6] = 0
    h = sps.lfilter(*sps.butter(2, [1800, 5500], "bandpass", fs=FS), h)
    _, H = sps.freqz(h, 1, 1024, fs=FS)
    return h / np.abs(H).max() * 10 ** (-att_db / 20)


def msg_db(h_fb: np.ndarray, n: int = 1024):
    f, H = sps.freqz(h_fb, 1, n, fs=FS)
    return f, -20 * np.log10(np.abs(H) + 1e-12)


def differential_pattern(theta_deg: np.ndarray, f: float, d: float = 0.01, tau: float = 0.0, c: float = 343.0):
    th = np.deg2rad(theta_deg)
    w = 2 * np.pi * f
    return np.abs(1 - np.exp(-1j * w * (tau + d * np.cos(th) / c)))
