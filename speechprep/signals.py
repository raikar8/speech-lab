"""Signals for the labs and figures, all generated from scratch (no datasets needed).

* synth_utterance()  speech-like audio from a source-filter model: voiced vowels with a pitch contour,
                     unvoiced fricatives, and pauses — plus the exact ground-truth speech/non-speech labels.
* noise()            white, pink, brown, babble, car-cabin and mains-hum noise.
* mix_at_snr()       add noise at an exact signal-to-noise ratio.
* synth_rir()        a synthetic room impulse response with a chosen RT60.
* stft()/istft()     analysis/synthesis used everywhere (periodic Hann, centred frames, weighted overlap-add).
* mel_filterbank()/log_mel()/mfcc()  the classic front-end.

Everything is NumPy + SciPy and deterministic given a seed.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

SR = 16000

# Average adult formant frequencies (Hz) and bandwidths, after Peterson & Barney (1952)-style tables.
VOWELS = {
    "i (beet)": (270, 2290, 3010),
    "ɪ (bit)": (390, 1990, 2550),
    "ɛ (bet)": (530, 1840, 2480),
    "æ (bat)": (660, 1720, 2410),
    "ɑ (father)": (730, 1090, 2440),
    "ɔ (bought)": (570, 840, 2410),
    "ʊ (book)": (440, 1020, 2240),
    "u (boot)": (300, 870, 2240),
    "ʌ (but)": (640, 1190, 2390),
    "ɝ (bird)": (490, 1350, 1690),
}
BANDWIDTHS = (80, 100, 140)


# ------------------------------------------------------------------ building blocks
def resonator(x: np.ndarray, f: float, bw: float, sr: int = SR) -> np.ndarray:
    """Second-order all-pole resonator (one formant) with unit gain at DC."""
    r = np.exp(-np.pi * bw / sr)
    theta = 2 * np.pi * f / sr
    a = [1.0, -2 * r * np.cos(theta), r * r]
    return sps.lfilter([sum(a)], a, x)


def glottal_source(f0: np.ndarray, sr: int = SR, jitter: float = 0.0, seed: int = 0) -> np.ndarray:
    """Pulse train whose instantaneous pitch follows f0 (Hz per sample), smoothed into a glottal-like pulse
    (−12 dB/octave tilt). jitter adds random period-to-period pitch variation (fraction of f0)."""
    rng = np.random.default_rng(seed)
    f0 = np.asarray(f0, float)
    if jitter:
        f0 = f0 * (1 + jitter * rng.standard_normal(len(f0)).cumsum() / np.sqrt(np.arange(1, len(f0) + 1)))
    phase = np.cumsum(f0 / sr)
    pulses = np.diff(np.floor(phase), prepend=0.0)
    # two real poles near DC give the -12 dB/oct spectral tilt of the glottal flow derivative
    src = sps.lfilter([1.0], [1, -1.94, 0.9409], pulses)
    return src - src.mean()


def vowel(name_or_formants, f0: float = 120.0, dur: float = 0.4, sr: int = SR, vibrato: float = 0.0,
          bandwidths=BANDWIDTHS, seed: int = 0) -> np.ndarray:
    """A steady vowel: glottal source through a cascade of formant resonators."""
    fm = VOWELS[name_or_formants] if isinstance(name_or_formants, str) else name_or_formants
    n = int(dur * sr)
    t = np.arange(n) / sr
    f0_track = f0 * (1 + vibrato * np.sin(2 * np.pi * 5 * t))
    y = glottal_source(f0_track, sr, seed=seed)
    for f, bw in zip(fm, bandwidths):
        y = resonator(y, f, bw, sr)
    y = sps.lfilter([1, -0.95], [1], y)  # lip radiation (+6 dB/oct)
    return _env(y, sr) / (np.abs(y).max() + 1e-9)


def fricative(kind: str = "s", dur: float = 0.12, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Unvoiced fricative: band-passed noise ('s' high, 'sh' mid-high, 'f' flat, 'h' broadband low)."""
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    w = rng.standard_normal(n)
    band = {"s": (4000, 7500), "sh": (2000, 5000), "f": (1000, 7500), "h": (300, 3500)}[kind]
    hi = min(band[1], sr / 2 * 0.95)
    b, a = sps.butter(4, [band[0] / (sr / 2), hi / (sr / 2)], btype="band")
    y = sps.lfilter(b, a, w)
    return _env(y, sr) / (np.abs(y).max() + 1e-9)


def _env(y: np.ndarray, sr: int, ramp: float = 0.015) -> np.ndarray:
    k = min(int(ramp * sr), len(y) // 2)
    e = np.ones(len(y))
    if k > 0:
        r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k))
        e[:k], e[-k:] = r, r[::-1]
    return y * e


@dataclass
class Segment:
    start: int  # sample index
    end: int
    kind: str   # "vowel" | "fricative" | "silence"
    label: str  # vowel name, fricative letter, or ""


def synth_utterance(seconds: float = 3.0, sr: int = SR, seed: int = 0, f0: float = 120.0,
                    pause_range=(0.12, 0.45), lead_silence: float = 0.4) -> tuple[np.ndarray, np.ndarray, list[Segment]]:
    """Speech-like audio with known ground truth.

    Words are 1–3 syllables; each syllable is an optional fricative onset followed by a vowel.
    Pitch falls slowly across each word (declination) with small jitter; words are separated by pauses.

    Returns (x, speech_mask, segments): x float in [-1, 1] at sr, a boolean mask per sample (True = speech),
    and a list of Segment for alignment demos.
    """
    rng = np.random.default_rng(seed)
    names = list(VOWELS)
    parts: list[np.ndarray] = []
    segs: list[Segment] = []
    pos = 0

    def add(y, kind, label):
        nonlocal pos
        parts.append(y)
        segs.append(Segment(pos, pos + len(y), kind, label))
        pos += len(y)

    add(np.zeros(int(lead_silence * sr)), "silence", "")
    total = int(seconds * sr)
    while pos < total - int(0.6 * sr):
        n_syl = rng.integers(1, 4)
        word_f0 = f0 * rng.uniform(0.9, 1.15)
        for s in range(n_syl):
            if rng.random() < 0.45:
                fk = rng.choice(["s", "sh", "f", "h"])
                add(0.35 * fricative(fk, rng.uniform(0.06, 0.13), sr, seed=int(rng.integers(1 << 30))), "fricative", fk)
            v = names[rng.integers(len(names))]
            dur = rng.uniform(0.12, 0.28)
            n = int(dur * sr)
            fs = word_f0 * (1 - 0.08 * s) * np.linspace(1.04, 0.96, n)
            y = glottal_source(fs, sr, jitter=0.002, seed=int(rng.integers(1 << 30)))
            fm = np.array(VOWELS[v]) * rng.uniform(0.95, 1.05)
            for f, bw in zip(fm, BANDWIDTHS):
                y = resonator(y, f, bw, sr)
            y = sps.lfilter([1, -0.95], [1], y)
            y = _env(y, sr) / (np.abs(y).max() + 1e-9) * rng.uniform(0.6, 1.0)
            add(y, "vowel", v)
        add(np.zeros(int(rng.uniform(*pause_range) * sr)), "silence", "")
    if pos < total:
        add(np.zeros(total - pos), "silence", "")
    x = np.concatenate(parts)[:total]
    mask = np.zeros(total, bool)
    for sg in segs:
        if sg.kind != "silence":
            mask[sg.start:min(sg.end, total)] = True
    x = 0.9 * x / (np.abs(x).max() + 1e-9)
    return x.astype(np.float64), mask, [s for s in segs if s.start < total]


# ------------------------------------------------------------------ noise, mixing, rooms
NOISE_KINDS = ["white", "pink", "brown", "babble", "car cabin", "mains hum"]


def noise(kind: str, n: int, sr: int = SR, seed: int = 1) -> np.ndarray:
    """Unit-RMS noise of the given kind."""
    rng = np.random.default_rng(seed)
    if kind == "white":
        y = rng.standard_normal(n)
    elif kind in ("pink", "brown"):
        spec = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / sr)
        f[0] = f[1]
        spec /= np.sqrt(f) if kind == "pink" else f
        y = np.fft.irfft(spec, n)
    elif kind == "babble":
        y = np.zeros(n)
        for k in range(6):
            u, _, _ = synth_utterance(n / sr + 0.5, sr, seed=seed * 97 + k, f0=rng.uniform(95, 220),
                                      pause_range=(0.05, 0.15), lead_silence=rng.uniform(0, 0.3))
            y += u[:n]
    elif kind == "car cabin":
        # low-frequency rumble (road + wind) plus engine firing harmonics
        b, a = sps.butter(2, 250 / (sr / 2))
        y = sps.lfilter(b, a, rng.standard_normal(n)) * 4
        t = np.arange(n) / sr
        rpm_hz = 32 * (1 + 0.03 * np.sin(2 * np.pi * 0.3 * t))
        ph = 2 * np.pi * np.cumsum(rpm_hz) / sr
        y += sum(0.6 / k * np.sin(k * ph) for k in range(1, 7))
        y += 0.05 * rng.standard_normal(n)
    elif kind == "mains hum":
        t = np.arange(n) / sr
        y = sum(1 / k * np.sin(2 * np.pi * 50 * k * t) for k in (1, 3, 5, 7)) + 0.02 * rng.standard_normal(n)
    else:
        raise ValueError(kind)
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-12)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x) ** 2) + 1e-20))


def mix_at_snr(clean: np.ndarray, nse: np.ndarray, snr_db: float, active: np.ndarray | None = None):
    """Scale noise so that 10·log10(P_speech / P_noise) = snr_db. If `active` (speech mask) is given, speech
    power is measured only where speech is present (the convention most enhancement papers use)."""
    nse = nse[:len(clean)]
    ps = np.mean(clean[active] ** 2) if active is not None and active.any() else np.mean(clean ** 2)
    pn = np.mean(nse ** 2) + 1e-20
    g = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return clean + g * nse, g * nse


def synth_rir(rt60: float, sr: int = SR, seed: int = 3, direct_delay: float = 0.002) -> np.ndarray:
    """Exponentially decaying noise tail (Polack's statistical model). Energy falls 60 dB in rt60 seconds."""
    rng = np.random.default_rng(seed)
    n = max(int(1.2 * rt60 * sr), 16)
    t = np.arange(n) / sr
    h = rng.standard_normal(n) * np.exp(-6.9078 * t / max(rt60, 1e-3))  # ln(1000) = 6.9078 → −60 dB in power
    d = int(direct_delay * sr)
    h[:d] = 0
    h[d] = 3.0  # direct path
    return h / np.abs(h).max()


def reverberate(x: np.ndarray, rt60: float, sr: int = SR, seed: int = 3) -> np.ndarray:
    if rt60 <= 0.0:
        return x
    y = sps.fftconvolve(x, synth_rir(rt60, sr, seed))[:len(x)]
    return y / (np.abs(y).max() + 1e-9) * np.abs(x).max()


# ------------------------------------------------------------------ time–frequency analysis
def window(kind: str, n: int) -> np.ndarray:
    """Periodic window of length n ('hann', 'hamming', 'rect', 'blackman')."""
    if kind == "rect":
        return np.ones(n)
    return sps.get_window(kind, n, fftbins=True)


def stft(x: np.ndarray, n_fft: int = 512, hop: int = 128, win: str = "hann", center: bool = True) -> np.ndarray:
    """Complex STFT, shape (frames, n_fft//2 + 1)."""
    if center:
        x = np.pad(x, n_fft // 2, mode="reflect" if len(x) > n_fft // 2 else "constant")
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None] + hop * np.arange(n_frames)[:, None]
    return np.fft.rfft(x[idx] * window(win, n_fft), axis=1)


def istft(X: np.ndarray, n_fft: int = 512, hop: int = 128, win: str = "hann", length: int | None = None,
          center: bool = True) -> np.ndarray:
    """Inverse STFT by weighted overlap-add (exact inverse of stft() when the window satisfies WOLA)."""
    w = window(win, n_fft)
    frames = np.fft.irfft(X, n_fft, axis=1) * w
    n = n_fft + hop * (len(X) - 1)
    y, norm = np.zeros(n), np.zeros(n)
    for i, f in enumerate(frames):
        y[i * hop:i * hop + n_fft] += f
        norm[i * hop:i * hop + n_fft] += w ** 2
    y /= np.maximum(norm, 1e-8)
    if center:
        y = y[n_fft // 2:]
    if length is not None:
        y = np.pad(y, (0, max(0, length - len(y))))[:length]
    return y


def db(x, floor: float = -100.0, power: bool = False):
    x = np.abs(x)
    v = 10 * np.log10(x + 1e-20) if power else 20 * np.log10(x + 1e-20)
    return np.maximum(v, floor)


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, float) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m, float) / 2595.0) - 1.0)


def mel_filterbank(n_mels: int, n_fft: int, sr: int = SR, fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    """(n_mels, n_fft//2+1) triangular filters, peak 1, centres equally spaced on the mel scale (HTK)."""
    fmax = fmax or sr / 2
    pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(f)))
    for m in range(n_mels):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        fb[m] = np.maximum(0, np.minimum((f - lo) / (c - lo + 1e-12), (hi - f) / (hi - c + 1e-12)))
    return fb


def log_mel(x: np.ndarray, sr: int = SR, n_fft: int = 400, hop: int = 160, n_mels: int = 80) -> np.ndarray:
    P = np.abs(stft(x, n_fft, hop)) ** 2
    return np.log(P @ mel_filterbank(n_mels, n_fft, sr).T + 1e-10)


def dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    """Orthonormal DCT-II matrix, as used for MFCCs."""
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None]
    M = np.cos(np.pi * k * (2 * n + 1) / (2 * n_in)) * np.sqrt(2 / n_in)
    M[0] /= np.sqrt(2)
    return M


def mfcc(x: np.ndarray, sr: int = SR, n_mfcc: int = 13, n_mels: int = 40, n_fft: int = 400, hop: int = 160):
    return log_mel(x, sr, n_fft, hop, n_mels) @ dct_matrix(n_mfcc, n_mels).T


def frame_signal(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    n = 1 + max(0, (len(x) - frame)) // hop
    idx = np.arange(frame)[None] + hop * np.arange(n)[:, None]
    return x[idx]


def frame_labels(mask: np.ndarray, frame: int, hop: int, thresh: float = 0.5) -> np.ndarray:
    """Per-frame speech label: True if more than `thresh` of the frame's samples are speech."""
    return frame_signal(mask.astype(float), frame, hop).mean(1) > thresh


# ------------------------------------------------------------------ metrics
def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    e = est[:n] - ref[:n]
    return float(10 * np.log10(np.sum(ref[:n] ** 2) / (np.sum(e ** 2) + 1e-20)))


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    """Scale-invariant SDR (Le Roux et al., 2019): project est onto ref, compare target to the residual."""
    n = min(len(ref), len(est))
    r, e = ref[:n] - ref[:n].mean(), est[:n] - est[:n].mean()
    alpha = np.dot(e, r) / (np.dot(r, r) + 1e-20)
    t = alpha * r
    return float(10 * np.log10(np.sum(t ** 2) / (np.sum((e - t) ** 2) + 1e-20)))


def seg_snr(ref: np.ndarray, est: np.ndarray, frame: int = 512, lo: float = -10, hi: float = 35) -> float:
    n = min(len(ref), len(est))
    R, E = frame_signal(ref[:n], frame, frame), frame_signal(est[:n] - ref[:n], frame, frame)
    s = 10 * np.log10((R ** 2).sum(1) / ((E ** 2).sum(1) + 1e-20) + 1e-20)
    return float(np.clip(s, lo, hi).mean())


# ------------------------------------------------------------------ I/O
def read_wav(data: bytes, target_sr: int = SR, max_seconds: float = 20.0) -> tuple[np.ndarray, int]:
    """Decode a WAV file's bytes to mono float64 at target_sr (first max_seconds only)."""
    from scipy.io import wavfile
    sr, x = wavfile.read(io.BytesIO(data))
    x = np.asarray(x)
    if x.dtype.kind == "i":
        x = x / float(np.iinfo(x.dtype).max)
    elif x.dtype.kind == "u":
        x = (x.astype(float) - 128) / 128
    x = x.astype(float)
    if x.ndim == 2:
        x = x.mean(1)
    x = x[: int(max_seconds * sr)]
    if sr != target_sr:
        from math import gcd
        g = gcd(sr, target_sr)
        x = sps.resample_poly(x, target_sr // g, sr // g)
    return x, target_sr


def to_wav_bytes(x: np.ndarray, sr: int = SR) -> bytes:
    """Float signal → 16-bit WAV bytes (peak-normalised if it would clip)."""
    from scipy.io import wavfile
    x = np.asarray(x, float)
    peak = np.abs(x).max() if len(x) else 0
    if peak > 1:
        x = x / peak
    buf = io.BytesIO()
    wavfile.write(buf, sr, (x * 32767).astype(np.int16))
    return buf.getvalue()
