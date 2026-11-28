"""Week 22 reference code: toy SLU with ASR-error injection, simultaneous-translation latency, a spread-spectrum
audio watermark with attacks, and detection-error metrics."""
from __future__ import annotations

import re

import numpy as np
import scipy.signal as sps

from . import signals as S

FS = S.SR

# ------------------------------------------------------------------ toy SLU
INTENTS = {
    "climate.set_temperature": ["set the temperature to {n} degrees", "make it {n} degrees", "temperature {n} please"],
    "climate.fan": ["turn the fan up", "more air please", "increase the fan speed"],
    "phone.call": ["call {name}", "phone {name} please", "ring {name} on mobile"],
    "nav.go": ["navigate to {place}", "take me to {place}", "directions to {place}"],
    "media.play": ["play some jazz", "play my driving playlist", "put on the radio"],
    "window.open": ["open the window", "roll down my window", "open the passenger window"],
}
KEYWORDS = {"climate.set_temperature": ["temperature", "degrees"], "climate.fan": ["fan", "air"],
            "phone.call": ["call", "phone", "ring"], "nav.go": ["navigate", "take me", "directions"],
            "media.play": ["play", "radio", "put on"], "window.open": ["window", "roll down"]}
NAMES = ["aditi", "maria", "john", "chen", "fatima"]
PLACES = ["main street", "the airport", "central station", "the office"]
VOCAB = sorted({w for ts in INTENTS.values() for t in ts for w in t.replace("{n}", "").replace("{name}", "")
                .replace("{place}", "").split()} | set(" ".join(NAMES + PLACES).split()) | {"twenty", "one"})


def make_commands(n: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = []
    names = list(INTENTS)
    for _ in range(n):
        intent = names[int(rng.integers(len(names)))]
        t = INTENTS[intent][int(rng.integers(len(INTENTS[intent])))]
        slots = {}
        if "{n}" in t:
            slots["value"] = str(int(rng.integers(16, 28)))
            t = t.replace("{n}", slots["value"])
        if "{name}" in t:
            slots["contact"] = NAMES[int(rng.integers(len(NAMES)))]
            t = t.replace("{name}", slots["contact"])
        if "{place}" in t:
            slots["place"] = PLACES[int(rng.integers(len(PLACES)))]
            t = t.replace("{place}", slots["place"])
        out.append((t, intent, slots))
    return out


def inject_errors(text: str, wer: float, rng) -> str:
    """Corrupt a transcript to roughly the given WER with substitutions (60 %), deletions (25 %), insertions (15 %)."""
    out = []
    for w in text.split():
        if rng.random() < wer:
            r = rng.random()
            if r < 0.6:
                out.append(VOCAB[int(rng.integers(len(VOCAB)))])
            elif r < 0.85:
                continue
            else:
                out += [w, VOCAB[int(rng.integers(len(VOCAB)))]]
        else:
            out.append(w)
    return " ".join(out)


def keyword_nlu(text: str):
    scores = {i: sum(bool(re.search(rf"\b{k}\b", text)) for k in ks) for i, ks in KEYWORDS.items()}
    intent = max(scores, key=scores.get) if max(scores.values()) > 0 else "none"
    slots = {}
    m = re.search(r"\b(\d{2})\b", text)
    if m:
        slots["value"] = m.group(1)
    for n in NAMES:
        if re.search(rf"\b{n}\b", text):
            slots["contact"] = n
    for p in PLACES:
        if p in text:
            slots["place"] = p
    return intent, slots


def slu_eval(wer: float, n: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    cmds = make_commands(n, seed)
    ok_int, slot_tp, slot_fp, slot_fn, task = 0, 0, 0, 0, 0
    for text, intent, slots in cmds:
        hyp = inject_errors(text, wer, rng)
        pi, ps = keyword_nlu(hyp)
        ok_int += pi == intent
        tp = sum(ps.get(k) == v for k, v in slots.items())
        slot_tp += tp
        slot_fn += len(slots) - tp
        slot_fp += sum(1 for k, v in ps.items() if slots.get(k) != v)
        task += (pi == intent) and all(ps.get(k) == v for k, v in slots.items())
    prec = slot_tp / max(slot_tp + slot_fp, 1)
    rec = slot_tp / max(slot_tp + slot_fn, 1)
    return {"intent accuracy": ok_int / n, "slot F1": 2 * prec * rec / max(prec + rec, 1e-9), "task success": task / n}


# ------------------------------------------------------------------ simultaneous translation
def wait_k_delays(n_src: int, n_tgt: int, k: int) -> np.ndarray:
    """g(i): number of source words read before emitting target word i (1-indexed i) under wait-k."""
    return np.minimum(k + np.arange(n_tgt), n_src)


def average_lagging(delays: np.ndarray, n_src: int, n_tgt: int) -> float:
    """AL (Ma et al., 2019): mean over i ≤ τ of g(i) − (i−1)·|x|/|y|, where τ is the first target index whose delay
    reaches the full source."""
    delays = np.asarray(delays, float)
    gamma = n_tgt / n_src
    reach = np.flatnonzero(delays >= n_src)
    tau = int(reach[0]) + 1 if len(reach) else len(delays)
    i = np.arange(1, tau + 1)
    return float(np.mean(delays[:tau] - (i - 1) / gamma))


# ------------------------------------------------------------------ spread-spectrum watermark
def _carrier(n: int, key: int) -> np.ndarray:
    rng = np.random.default_rng(key)
    c = rng.choice([-1.0, 1.0], n)
    # keep the watermark in 1–4 kHz: survives telephone band-limiting and is partly masked by speech
    return sps.lfilter(*sps.butter(4, [1000, 4000], "bandpass", fs=FS), c)


def wm_embed(x: np.ndarray, bits: np.ndarray, key: int = 7, strength_db: float = -25.0,
             informed: bool = True) -> np.ndarray:
    """Spread each bit over one segment (len(x)/len(bits) samples) with a keyed pseudo-noise carrier c (1–4 kHz).
    The amplitude follows the segment's RMS at `strength_db` (crude perceptual scaling; silent segments get a small
    floor). With `informed=True` the encoder also removes the host's own projection onto the carrier ("improved
    spread spectrum", Malvar & Florêncio, 2003), so the speech itself no longer interferes with detection."""
    n = len(x) // len(bits)
    c = _carrier(n * len(bits), key)
    y = x.astype(float).copy()
    for i, b in enumerate(bits):
        seg = slice(i * n, (i + 1) * n)
        cs = c[seg] / (np.linalg.norm(c[seg]) + 1e-12)
        amp = 10 ** (strength_db / 20) * max(S.rms(x[seg]), 1e-3) * np.sqrt(n)
        mu = amp * (2 * b - 1) - (x[seg] @ cs if informed else 0.0)
        y[seg] += mu * cs
    return y


def wm_detect(y: np.ndarray, n_bits: int, key: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Correlate each segment with the carrier; returns (bits, normalised correlation scores)."""
    n = len(y) // n_bits
    c = _carrier(n * n_bits, key)
    y = np.asarray(y[:n * n_bits], float)
    scores = np.array([np.dot(y[i * n:(i + 1) * n], c[i * n:(i + 1) * n]) /
                       (np.linalg.norm(y[i * n:(i + 1) * n]) * np.linalg.norm(c[i * n:(i + 1) * n]) + 1e-12)
                       for i in range(n_bits)])
    return (scores > 0).astype(int), scores


ATTACKS = ["none", "white noise 20 dB", "μ-law 8-bit", "resample 16→8→16 kHz", "low-pass 3.4 kHz", "gain −12 dB",
           "time shift 5 ms", "MP3-like (drop > 6 kHz + quantise)"]


def attack(y: np.ndarray, kind: str, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "none":
        return y
    if kind == "white noise 20 dB":
        return S.mix_at_snr(y, rng.standard_normal(len(y)), 20)[0]
    if kind == "μ-law 8-bit":
        from .coding import mulaw_decode, mulaw_encode
        return mulaw_decode(mulaw_encode(np.clip(y, -1, 1)))
    if kind == "resample 16→8→16 kHz":
        return sps.resample_poly(sps.resample_poly(y, 1, 2), 2, 1)[:len(y)]
    if kind == "low-pass 3.4 kHz":
        return sps.sosfiltfilt(sps.butter(8, 3400, fs=FS, output="sos"), y)
    if kind == "gain −12 dB":
        return y * 10 ** (-12 / 20)
    if kind == "time shift 5 ms":
        return np.r_[np.zeros(80), y[:-80]]
    if kind == "MP3-like (drop > 6 kHz + quantise)":
        z = sps.sosfiltfilt(sps.butter(8, 6000, fs=FS, output="sos"), y)
        return np.round(z * 256) / 256
    raise ValueError(kind)


# ------------------------------------------------------------------ detection metrics
def det_curve(bona: np.ndarray, spoof: np.ndarray, n: int = 400):
    """Higher score = more bona fide. Returns thresholds, false-acceptance (spoof accepted) and false-rejection
    (bona fide rejected) rates."""
    th = np.linspace(min(bona.min(), spoof.min()), max(bona.max(), spoof.max()), n)
    far = np.array([(spoof >= t).mean() for t in th])
    frr = np.array([(bona < t).mean() for t in th])
    return th, far, frr


def eer(bona: np.ndarray, spoof: np.ndarray) -> tuple[float, float]:
    th, far, frr = det_curve(bona, spoof, 2000)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(th[i])
