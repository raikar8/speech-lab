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
    kind: str   # "vowel" | "fricative" | "plosive" | "nasal" | "silence"
    label: str  # vowel name, consonant letter, or ""


# consonant inventory of the synthesiser: place-dependent burst band and F2 locus (Hz)
PLOSIVES = {"b": (True, (300, 1500), 1000), "d": (True, (2500, 6000), 1800), "g": (True, (1500, 3200), 2300),
            "p": (False, (300, 1500), 1000), "t": (False, (2500, 6000), 1800), "k": (False, (1500, 3200), 2300)}
NASALS = {"m": 1000.0, "n": 1700.0}      # anti-resonance (zero) frequency of the nasal murmur
FRICATIVES = ["s", "sh", "f", "h"]
FRIC_LEVEL = {"s": 0.35, "sh": 0.35, "f": 0.12, "h": 0.1}   # /f/ and /h/ are weak


def rosenberg_source(f0: np.ndarray, sr: int = SR, open_q: float = 0.5, jitter: float = 0.01, shimmer: float = 0.05,
                     seed: int = 0) -> np.ndarray:
    """Glottal flow derivative from Rosenberg pulses (rising cosine opening, falling closing phase), one pulse per
    period of the per-sample f0 track, with random period (jitter) and amplitude (shimmer) perturbations."""
    rng = np.random.default_rng(seed)
    n = len(f0)
    flow = np.zeros(n)
    t = 0.0
    while t < n:
        i = int(t)
        T = sr / max(f0[min(i, n - 1)], 40.0) * (1 + jitter * rng.standard_normal())
        Tp, Tn = int(open_q * 0.7 * T), max(1, int(open_q * 0.3 * T))
        a = 1 + shimmer * rng.standard_normal()
        pulse = np.r_[0.5 * (1 - np.cos(np.pi * np.arange(Tp) / max(Tp, 1))), np.cos(0.5 * np.pi * np.arange(Tn) / Tn)]
        j = min(n, i + len(pulse))
        flow[i:j] += a * pulse[:j - i]
        t += max(T, 2.0)
    return np.diff(flow, prepend=0.0)


def _tv_formant_filter(src: np.ndarray, tracks: np.ndarray, bws, sr: int = SR, block: int = 80,
                       zeros: np.ndarray | None = None) -> np.ndarray:
    """Cascade of second-order resonators whose frequencies follow `tracks` (n, n_formants), updated every block
    (5 ms); optional anti-resonance track `zeros` (n,) for nasals. When the coefficients change, the filter state is
    rebuilt from the past inputs and outputs (direct-form I semantics, `lfiltic`), so moving formants do not click."""
    def tv(y, coef_fn):
        out = np.zeros_like(y)
        for b0 in range(0, len(y), block):
            b, a = coef_fn(min(b0 + block // 2, len(y) - 1))
            seg = y[b0:b0 + block]
            if b0 == 0:
                zi = np.zeros(max(len(a), len(b)) - 1)
            else:
                zi = sps.lfiltic(b, a, out[max(0, b0 - 2):b0][::-1], y[max(0, b0 - 2):b0][::-1])
            out[b0:b0 + block], _ = sps.lfilter(b, a, seg, zi=zi)
        return out

    y = np.asarray(src, float)
    for fi in range(tracks.shape[1]):
        r = np.exp(-np.pi * bws[fi] / sr)

        def res(i, fi=fi, r=r):
            a = np.array([1.0, -2 * r * np.cos(2 * np.pi * tracks[i, fi] / sr), r * r])
            return np.array([a.sum()]), a
        y = tv(y, res)
    if zeros is not None:
        rz = np.exp(-np.pi * 150 / sr)

        def zer(i):
            bz = np.array([1.0, -2 * rz * np.cos(2 * np.pi * zeros[i] / sr), rz * rz])
            return bz / bz.sum(), np.array([1.0])
        y = tv(y, zer)
    return y


def _band_noise(n: int, lo: float, hi: float, rng, sr: int = SR) -> np.ndarray:
    hi = min(hi, sr / 2 * 0.95)
    b, a = sps.butter(4, [lo / (sr / 2), hi / (sr / 2)], btype="band")
    return sps.lfilter(b, a, rng.standard_normal(n))


def synth_syllable(onset: str | None, vowel_name: str, f0_start: float, f0_end: float, sr: int = SR, seed: int = 0,
                   vowel_dur: float = 0.18, coda: str | None = None, vot: float | None = None):
    """One CV(N) syllable with realistic acoustic cues. Returns (audio, list of (kind, label, n_samples))."""
    rng = np.random.default_rng(seed)
    parts, labels = [], []
    F = np.array(VOWELS[vowel_name], float) * rng.uniform(0.96, 1.04)
    nv = int(vowel_dur * sr)
    trans = int(0.045 * sr)
    tracks = np.tile(F, (nv, 1))
    if onset in PLOSIVES:
        voiced, band, locus = PLOSIVES[onset]
        closure = int(rng.uniform(0.04, 0.07) * sr)
        burst = int(0.008 * sr)
        vot_s = vot if vot is not None else (rng.uniform(0.008, 0.02) if voiced else rng.uniform(0.045, 0.075))
        vot = int(vot_s * sr)
        clo = np.zeros(closure)
        if voiced:   # voice bar: low-frequency periodic energy during the closure
            clo = sps.lfilter(*sps.butter(2, 400 / (sr / 2)), rosenberg_source(np.full(closure, f0_start), sr, seed=seed))
            clo = 0.05 * clo / (np.abs(clo).max() + 1e-9)
        bu = _band_noise(burst, *band, rng, sr)
        bu = (0.2 if band[0] < 1000 else 0.35) * bu / (np.abs(bu).max() + 1e-9) * np.hanning(burst)   # labials weakest
        asp = np.zeros(0)
        if vot > burst:   # aspiration: noise shaped by the upcoming vowel's formants
            na = vot - burst
            # aspiration = turbulence at the open glottis exciting the upper formants; F1 is missing (F1 cutback)
            hp = sps.lfilter(*sps.butter(2, 600 / (sr / 2), "high"), rng.standard_normal(na))
            asp = _tv_formant_filter(hp, np.tile(F[1:], (na, 1)), BANDWIDTHS[1:], sr)
            fade = np.minimum(1.0, np.linspace(na / max(1, int(0.004 * sr)), 0, na))   # no click into the vowel
            asp = 0.12 * asp / (np.abs(asp).max() + 1e-9) * np.linspace(1, 0.6, na) * fade
        parts += [clo, bu, asp]
        labels.append(("plosive", onset, closure + burst + len(asp)))
        start_f = F.copy()
        start_f[0] = 250.0
        start_f[1] = locus
        k = min(trans, nv)
        tracks[:k] = start_f + (F - start_f) * np.linspace(0, 1, k)[:, None]
    elif onset in NASALS:
        nn = int(rng.uniform(0.06, 0.09) * sr)
        mur_tracks = np.tile([260.0, 1150.0, 2400.0], (nn, 1))
        src = rosenberg_source(np.full(nn, f0_start), sr, seed=seed + 1)
        mur = _tv_formant_filter(src, mur_tracks, (60, 200, 250), sr, zeros=np.full(nn, NASALS[onset]))
        mur = sps.lfilter([1, -0.95], [1], mur)
        mur = 0.3 * _env(mur, sr) / (np.abs(mur).max() + 1e-9)
        parts.append(mur)
        labels.append(("nasal", onset, nn))
        start_f = F.copy()
        start_f[0] = 300.0
        start_f[1] = 1100.0 if onset == "m" else 1700.0
        k = min(trans, nv)
        tracks[:k] = start_f + (F - start_f) * np.linspace(0, 1, k)[:, None]
    elif onset in FRICATIVES:
        fr = FRIC_LEVEL[onset] * fricative(onset, rng.uniform(0.08, 0.14), sr, seed=seed)
        parts.append(fr)
        labels.append(("fricative", onset, len(fr)))
    f0 = np.linspace(f0_start, f0_end, nv)
    src = rosenberg_source(f0, sr, seed=seed + 2)
    v = _tv_formant_filter(src, tracks, BANDWIDTHS, sr)
    v = sps.lfilter([1, -0.95], [1], v)
    v = _env(v, sr, 0.02) / (np.abs(v).max() + 1e-9) * rng.uniform(0.7, 1.0)
    parts.append(v)
    labels.append(("vowel", vowel_name, nv))
    if coda in NASALS:
        nn = int(0.06 * sr)
        src = rosenberg_source(np.full(nn, f0_end), sr, seed=seed + 3)
        mur = _tv_formant_filter(src, np.tile([260.0, 1150.0, 2400.0], (nn, 1)), (60, 200, 250), sr,
                                 zeros=np.full(nn, NASALS[coda]))
        mur = 0.25 * _env(sps.lfilter([1, -0.95], [1], mur), sr) / (np.abs(mur).max() + 1e-9)
        parts.append(mur)
        labels.append(("nasal", coda, nn))
    return np.concatenate(parts), labels


def synth_utterance(seconds: float = 3.0, sr: int = SR, seed: int = 0, f0: float = 120.0,
                    pause_range=(0.12, 0.45), lead_silence: float = 0.4) -> tuple[np.ndarray, np.ndarray, list[Segment]]:
    """Speech-like audio with known ground truth.

    Words have 1–3 syllables of the form (C)V(N): plosive onsets with closure, burst and voice-onset time, nasal and
    fricative onsets, formant transitions from the consonant's locus into each vowel, Rosenberg glottal pulses with
    jitter and shimmer, falling pitch across each word (declination) and a phrase-final fall, and pauses between words.

    Returns (x, speech_mask, segments): x float in [-1, 1] at sr, a boolean mask per sample (True = speech, including
    plosive closures inside words), and a list of Segment for alignment demos.
    """
    rng = np.random.default_rng(seed)
    names = list(VOWELS)
    onsets = list(PLOSIVES) + list(NASALS) + FRICATIVES + [None, None]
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
        n_syl = int(rng.integers(1, 4))
        word_f0 = f0 * rng.uniform(0.92, 1.12)
        for s in range(n_syl):
            last = s == n_syl - 1
            fa = word_f0 * (1 - 0.06 * s)
            fb = fa * (0.85 if last else 0.97)
            y, labs = synth_syllable(onsets[int(rng.integers(len(onsets)))], names[int(rng.integers(len(names)))],
                                     fa, fb, sr, seed=int(rng.integers(1 << 30)),
                                     vowel_dur=rng.uniform(0.12, 0.26) * (1.3 if last else 1.0),
                                     coda=("m" if rng.random() < 0.5 else "n") if rng.random() < 0.2 else None)
            off = 0
            for kind, label, n in labs:
                add(y[off:off + n], kind, label)
                off += n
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
