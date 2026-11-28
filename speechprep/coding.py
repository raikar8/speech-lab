"""Week 19 reference code: toy speech codecs (μ-law, ADPCM, LPC vocoder, toy CELP), LSFs, MDCT and packet-loss
concealment. Readable teaching implementations — not bit-exact to any standard."""
from __future__ import annotations

import numpy as np
import scipy.signal as sps

from . import signals as S

FS = S.SR


# ------------------------------------------------------------------ waveform coders
def mulaw_encode(x: np.ndarray, mu: int = 255, bits: int = 8) -> np.ndarray:
    y = np.sign(x) * np.log1p(mu * np.minimum(np.abs(x), 1)) / np.log1p(mu)
    q = 2 ** bits
    return np.clip(np.round((y + 1) / 2 * (q - 1)), 0, q - 1).astype(int)


def mulaw_decode(c: np.ndarray, mu: int = 255, bits: int = 8) -> np.ndarray:
    y = c / (2 ** bits - 1) * 2 - 1
    return np.sign(y) * ((1 + mu) ** np.abs(y) - 1) / mu


def adpcm_codec(x: np.ndarray, bits: int = 4, a: float = 0.9):
    """First-order-predictor ADPCM with a Jayant-style adaptive step. Returns (codes, decoded)."""
    levels = 2 ** (bits - 1)
    mult = np.r_[np.full(levels // 2, 0.9), np.linspace(1.2, 2.0, levels - levels // 2)]   # per |code| magnitude
    step, pred = 0.01, 0.0
    codes = np.zeros(len(x), int)
    y = np.zeros(len(x))
    prev = 0.0
    for n, xn in enumerate(x):
        pred = a * prev
        e = xn - pred
        c = int(np.clip(np.round(e / step), -levels, levels - 1))
        codes[n] = c
        y[n] = pred + c * step
        prev = y[n]
        step = float(np.clip(step * mult[min(abs(c), levels - 1)], 1e-4, 0.5))
    return codes, y


# ------------------------------------------------------------------ LPC, LSF
def lpc(frame: np.ndarray, p: int = 10) -> np.ndarray:
    """Autocorrelation-method LPC with a Hamming window and lag window; returns a = [1, a1..ap] (A(z))."""
    w = frame * np.hamming(len(frame))
    r = np.correlate(w, w, "full")[len(w) - 1:len(w) + p]
    r[0] *= 1.0001
    r *= np.exp(-0.5 * (2 * np.pi * 60 / FS * np.arange(p + 1)) ** 2)
    if r[0] <= 0:
        return np.r_[1.0, np.zeros(p)]
    a = np.zeros(p + 1)
    a[0] = 1.0
    err = r[0]
    for i in range(1, p + 1):
        k = -(r[i] + a[1:i] @ r[i - 1:0:-1]) / err
        a[1:i + 1] = a[1:i + 1] + k * np.r_[a[i - 1:0:-1], 1.0]
        err *= 1 - k * k
    return a


def lpc_to_lsf(a: np.ndarray) -> np.ndarray:
    """LSFs (radians, ascending) from A(z) = [1, a1..ap] via the roots of P and Q."""
    a = np.asarray(a, float)
    ext = np.r_[a, 0.0]
    P = ext + ext[::-1]
    Q = ext - ext[::-1]
    angs = np.angle(np.r_[np.roots(P), np.roots(Q)])
    angs = angs[(angs > 1e-6) & (angs < np.pi - 1e-6)]
    return np.sort(angs)


def lsf_to_lpc(lsf: np.ndarray) -> np.ndarray:
    lsf = np.sort(np.asarray(lsf, float))
    p = len(lsf)
    pz = np.array([1.0])
    qz = np.array([1.0])
    for w in lsf[0::2]:
        pz = np.convolve(pz, [1, -2 * np.cos(w), 1])
    for w in lsf[1::2]:
        qz = np.convolve(qz, [1, -2 * np.cos(w), 1])
    if p % 2 == 0:
        pz = np.convolve(pz, [1, 1])
        qz = np.convolve(qz, [1, -1])
    else:
        qz = np.convolve(qz, [1, 0, -1])
    return ((pz + qz) / 2)[:p + 1]


def spectral_distortion(a1: np.ndarray, a2: np.ndarray, n: int = 512) -> float:
    _, h1 = sps.freqz(1, a1, n)
    _, h2 = sps.freqz(1, a2, n)
    d = 20 * np.log10(np.abs(h1) + 1e-12) - 20 * np.log10(np.abs(h2) + 1e-12)
    return float(np.sqrt(np.mean(d ** 2)))


def quantize_lsf(lsf: np.ndarray, bits: int) -> np.ndarray:
    """Uniform scalar quantisation of each LSF on (0, π), then re-sorted with a minimum spacing (keeps stability)."""
    q = 2 ** bits
    idx = np.clip(np.round(lsf / np.pi * q - 0.5), 0, q - 1)
    out = (idx + 0.5) / q * np.pi
    out = np.sort(out)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + 0.01)
    return np.minimum(out, np.pi - 0.01)


# ------------------------------------------------------------------ pitch and the LPC vocoder
def pitch_period(frame: np.ndarray, fmin: float = 70, fmax: float = 350, vthresh: float = 0.35):
    fr = frame - frame.mean()
    e = fr @ fr
    if e < 1e-7:
        return None
    lo, hi = int(FS / fmax), int(FS / fmin)
    r = np.correlate(fr, fr, "full")[len(fr) - 1:]
    rn = r / (e + 1e-12)
    lag = lo + int(np.argmax(rn[lo:hi]))
    return lag if rn[lag] > vthresh else None


def lpc_vocoder(x: np.ndarray, p: int = 10, frame: int = 320, lsf_bits: int | None = None):
    """LPC-10-style vocoder: per 20 ms frame send LPC (optionally LSF-quantised), gain, pitch/voicing.
    Returns (decoded, bits_per_second estimate)."""
    out = np.zeros(len(x))
    phase = 0
    zi = np.zeros(p)
    n_fr = len(x) // frame
    rng = np.random.default_rng(0)
    for i in range(n_fr):
        seg = x[i * frame:(i + 1) * frame]
        win = x[max(0, i * frame - frame // 2):(i + 1) * frame + frame // 2]
        a = lpc(win, p)
        if lsf_bits:
            a = lsf_to_lpc(quantize_lsf(lpc_to_lsf(a), lsf_bits))
        res = sps.lfilter(a, 1, seg)
        g = np.sqrt(np.mean(res ** 2) + 1e-12)
        T = pitch_period(win)
        if T:
            exc = np.zeros(frame)
            while phase < frame:
                exc[phase] = np.sqrt(T)
                phase += T
            phase -= frame
        else:
            exc = rng.standard_normal(frame)
            phase = 0
        exc *= g / (np.sqrt(np.mean(exc ** 2)) + 1e-12)
        out[i * frame:(i + 1) * frame], zi = sps.lfilter([1.0], a, exc, zi=zi)
    bits = (p * (lsf_bits or 6)) + 5 + 7 + 1          # LSFs + gain + pitch + V/UV per frame
    return out, bits * FS / frame


# ------------------------------------------------------------------ toy CELP (analysis-by-synthesis)
def celp_codec(x: np.ndarray, p: int = 10, frame: int = 320, sub: int = 80, n_pulses: int = 4, gamma1: float = 0.92,
               gamma2: float = 0.6, weighted: bool = True, seed: int = 0):
    """Toy ACELP: per subframe pick the pitch lag (adaptive codebook) by analysis-by-synthesis, then n_pulses signed
    pulses (greedy search), minimising the perceptually weighted error. Returns (decoded, kbit/s estimate)."""
    out = np.zeros(len(x))
    exc_hist = np.zeros(400)
    zi_syn = np.zeros(p)
    n_fr = len(x) // frame
    for i in range(n_fr):
        win = x[max(0, i * frame - frame // 2):(i + 1) * frame + frame // 2]
        a = lpc(win, p)
        aw1 = a * gamma1 ** np.arange(p + 1)
        aw2 = a * gamma2 ** np.arange(p + 1)
        for s0 in range(0, frame, sub):
            n0 = i * frame + s0
            target = x[n0:n0 + sub]
            # zero-input response of the synthesis filter (memory from previous subframes)
            zir, _ = sps.lfilter([1.0], a, np.zeros(sub), zi=zi_syn)

            def wfilt(sig):
                return sps.lfilter(aw1, aw2, sig) if weighted else sig
            tw = wfilt(target - zir)
            h = sps.lfilter([1.0], a, np.r_[1.0, np.zeros(sub - 1)])
            hw = wfilt(h)
            Hm = np.array([np.r_[np.zeros(k), hw[:sub - k]] for k in range(sub)]).T   # column k = response to pulse k
            L = len(exc_hist)
            # adaptive codebook: lags 20..143 (past excitation, periodically extended for lags shorter than a subframe)
            best = (np.inf, 0, 0.0, np.zeros(sub))
            for T in range(20, 144):
                v = exc_hist[L - T:L - T + sub] if T >= sub else np.tile(exc_hist[L - T:], sub // T + 1)[:sub]
                yv = Hm @ v
                den = yv @ yv
                if den <= 1e-12:
                    continue
                g = np.clip((tw @ yv) / den, 0, 1.2)
                err = np.sum((tw - g * yv) ** 2)
                if err < best[0]:
                    best = (err, T, g, v)
            _, T, gp, v = best
            resid = tw - gp * (Hm @ v)
            # fixed codebook: greedy signed pulses on the residual target
            c = np.zeros(sub)
            r = resid.copy()
            for _ in range(n_pulses):
                corr = Hm.T @ r
                k = int(np.argmax(np.abs(corr)))
                c[k] += np.sign(corr[k])
                gtmp = (resid @ (Hm @ c)) / ((Hm @ c) @ (Hm @ c) + 1e-12)
                r = resid - gtmp * (Hm @ c)
            yc = Hm @ c
            gc = (resid @ yc) / (yc @ yc + 1e-12)
            e = gp * v + gc * c
            y, zi_syn = sps.lfilter([1.0], a, e, zi=zi_syn)
            out[n0:n0 + sub] = y
            exc_hist = np.r_[exc_hist[sub:], e]
    # bits: LSF 36 per frame; per subframe lag 8, pulses n_pulses*(7 pos+1 sign), gains 7
    bits = 36 + (frame // sub) * (8 + n_pulses * 8 + 7)
    return out, bits * FS / frame / 1000


# ------------------------------------------------------------------ MDCT
def mdct_window(N: int) -> np.ndarray:
    n = np.arange(2 * N)
    return np.sin(np.pi * (n + 0.5) / (2 * N))


def mdct(block: np.ndarray, N: int) -> np.ndarray:
    n = np.arange(2 * N)[None, :]
    k = np.arange(N)[:, None]
    C = np.cos(np.pi / N * (n + 0.5 + N / 2) * (k + 0.5))
    return C @ block


def imdct(coefs: np.ndarray, N: int) -> np.ndarray:
    n = np.arange(2 * N)[:, None]
    k = np.arange(N)[None, :]
    C = np.cos(np.pi / N * (n + 0.5 + N / 2) * (k + 0.5))
    return (2 / N) * (C @ coefs)


def mdct_codec(x: np.ndarray, N: int = 160, step: float = 0.0, keep: int | None = None):
    """Windowed MDCT analysis/synthesis with optional uniform quantisation (step) or band-limiting (keep bins).
    Returns (y, per-block outputs before overlap-add for illustration)."""
    w = mdct_window(N)
    pad = np.r_[np.zeros(N), x, np.zeros(2 * N)]
    y = np.zeros(len(pad))
    for t in range(0, len(pad) - 2 * N + 1, N):
        Xk = mdct(w * pad[t:t + 2 * N], N)
        if step > 0:
            Xk = np.round(Xk / step) * step
        if keep is not None:
            Xk[keep:] = 0
        y[t:t + 2 * N] += w * imdct(Xk, N)
    return y[N:N + len(x)]


# ------------------------------------------------------------------ packet loss and concealment
def loss_pattern(n_frames: int, rate: float, burst: float = 1.0, seed: int = 0) -> np.ndarray:
    """Gilbert-style loss: `rate` = average loss, `burst` = mean burst length in frames."""
    rng = np.random.default_rng(seed)
    if rate <= 0:
        return np.zeros(n_frames, bool)
    p_gb = rate / (burst * (1 - rate))       # good → bad
    p_bg = 1 / burst                           # bad → good
    lost = np.zeros(n_frames, bool)
    bad = False
    for i in range(n_frames):
        bad = (rng.random() < p_gb) if not bad else (rng.random() >= p_bg)
        lost[i] = bad
    return lost


def conceal(x: np.ndarray, lost: np.ndarray, frame: int = 320, method: str = "repeat-pitch") -> np.ndarray:
    """Apply losses (frame-wise) and conceal them: 'zero', 'repeat-frame', or 'repeat-pitch' (G.711 Appendix I
    style: repeat the last pitch period with an overlap-add and a fade over consecutive losses)."""
    y = x.copy()
    hist_ok = None
    consec = 0
    for i, l in enumerate(lost):
        s, e = i * frame, min((i + 1) * frame, len(x))
        if s >= len(x):
            break
        if not l:
            consec = 0
            hist_ok = y[max(0, s - 3 * frame):e].copy()
            continue
        consec += 1
        n = e - s
        if method == "zero" or hist_ok is None:
            y[s:e] = 0
            continue
        if method == "repeat-frame":
            y[s:e] = hist_ok[-frame:][:n] * 0.7 ** (consec - 1)
            continue
        T = pitch_period(hist_ok[-640:]) or 160
        period = hist_ok[-T:]
        rep = np.tile(period, n // T + 2)[:n]
        fade = np.clip(1 - (consec - 1 + np.arange(n) / n) * 0.5, 0, 1)
        rep = rep * fade
        ov = min(40, s)
        if ov:
            ramp = np.linspace(0, 1, ov)
            y[s - ov:s] = y[s - ov:s] * (1 - ramp) + np.tile(period, ov // T + 2)[-ov:] * ramp
        y[s:e] = rep
        hist_ok = np.r_[hist_ok, rep][-3 * frame:]
    return y
