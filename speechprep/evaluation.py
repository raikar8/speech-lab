"""Evaluation harness: text normalisation + WER/CER with bootstrap CIs, active speech level, quality metrics, MOS
statistics. Used by week 18, the quality lab and the notebooks; importable on its own:

    from speechprep.evaluation import wer_report, active_speech_level, quality_report, mos_ci

Optional dependencies: ``pystoi`` (STOI/ESTOI) and ``pesq`` (PESQ — note ITU-T deleted P.862 in 2024; reported for
comparability with papers only). Everything else is NumPy/SciPy.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import scipy.signal as sps
import scipy.stats as stats

from . import signals as S

# ------------------------------------------------------------------ text normalisation (Whisper-style, English)
_NUM_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
              "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
              "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
              "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
              "seventy": "70", "eighty": "80", "ninety": "90", "hundred": "100"}
_SPELLING = {"colour": "color", "favourite": "favorite", "centre": "center", "metre": "meter", "litre": "liter",
             "analyse": "analyze", "organise": "organize", "recognise": "recognize", "behaviour": "behavior",
             "grey": "gray", "mum": "mom", "okay": "ok", "o.k.": "ok"}
_FILLERS = {"uh", "um", "uhm", "er", "erm", "ah", "hmm", "mm", "mhm"}
_CONTRACTIONS = {"won't": "will not", "can't": "can not", "cannot": "can not", "n't": " not", "'re": " are",
                 "'ve": " have", "'ll": " will", "'d": " would", "'m": " am", "let's": "let us", "it's": "it is",
                 "that's": "that is", "what's": "what is", "there's": "there is", "he's": "he is", "she's": "she is"}


def normalize_text(s: str, numbers: bool = True, drop_fillers: bool = True) -> str:
    """A compact English normaliser in the spirit of Whisper's EnglishTextNormalizer: lower-case, strip accents and
    punctuation, expand common contractions, unify US/UK spellings, number words → digits (simple cases), drop
    fillers and bracketed annotations. Always report WER with the *same* normaliser for every system."""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[\[\(<][^\]\)>]*[\]\)>]", " ", s)          # [noise], (laughs), <unk>
    s = s.replace("’", "'")
    for k, v in _CONTRACTIONS.items():
        s = s.replace(k, v)
    s = re.sub(r"(\d),(\d)", r"\1\2", s)                        # 1,000 -> 1000
    s = re.sub(r"%", " percent", s)
    s = re.sub(r"[^\w\s']", " ", s)
    s = s.replace("'", "")
    words = []
    for w in s.split():
        w = _SPELLING.get(w, w)
        if drop_fillers and w in _FILLERS:
            continue
        if numbers and w in _NUM_WORDS:
            w = _NUM_WORDS[w]
        if words and w.isdigit() and len(w) == 1 and w != "0" and words[-1] in ("20", "30", "40", "50", "60", "70", "80",
                                                                               "90"):
            words[-1] = str(int(words[-1]) + int(w))      # twenty five -> 25
            continue
        words.append(w)
    return " ".join(words)


def edit_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) of the minimum edit alignment."""
    R, H = len(ref), len(hyp)
    d = np.zeros((R + 1, H + 1), dtype=np.int32)
    d[:, 0] = np.arange(R + 1)
    d[0, :] = np.arange(H + 1)
    for i in range(1, R + 1):
        for j in range(1, H + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, sub, dele, ins = R, H, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            sub += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return sub, dele, ins


@dataclass
class WerResult:
    wer: float
    ci: tuple[float, float]
    n_words: int
    n_utts: int
    sub: int
    dele: int
    ins: int
    per_utt_errors: np.ndarray
    per_utt_words: np.ndarray


def _bootstrap_ratio(err: np.ndarray, words: np.ndarray, n_boot: int, seed: int, groups: np.ndarray | None = None):
    rng = np.random.default_rng(seed)
    if groups is not None:          # resample whole groups (speakers)
        ug = np.unique(groups)
        ge = np.array([err[groups == g].sum() for g in ug])
        gw = np.array([words[groups == g].sum() for g in ug])
        err, words = ge, gw
    n = len(err)
    idx = rng.integers(0, n, (n_boot, n))
    return err[idx].sum(1) / np.maximum(words[idx].sum(1), 1)


def wer_report(refs: list[str], hyps: list[str], normalize: bool = True, char: bool = False, n_boot: int = 2000,
               seed: int = 0, speakers: list[str] | None = None) -> WerResult:
    """Corpus WER (or CER) = Σ errors / Σ reference words, with a 95 % bootstrap CI over utterances (or speakers)."""
    errs, words, tot = [], [], np.zeros(3, int)
    for r, h in zip(refs, hyps):
        if normalize:
            r, h = normalize_text(r), normalize_text(h)
        rt, ht = (list(r.replace(" ", "")), list(h.replace(" ", ""))) if char else (r.split(), h.split())
        c = edit_counts(rt, ht)
        tot += c
        errs.append(sum(c))
        words.append(len(rt))
    errs, words = np.array(errs), np.array(words)
    boots = _bootstrap_ratio(errs, words, n_boot, seed, np.array(speakers) if speakers is not None else None)
    return WerResult(errs.sum() / max(words.sum(), 1), (float(np.percentile(boots, 2.5)),
                                                        float(np.percentile(boots, 97.5))),
                     int(words.sum()), len(refs), int(tot[0]), int(tot[1]), int(tot[2]), errs, words)


def paired_bootstrap(err_a: np.ndarray, err_b: np.ndarray, words: np.ndarray, n_boot: int = 5000, seed: int = 0):
    """Difference WER_b − WER_a on the same utterances: (delta, 95 % CI, p-value that b is not better than a)."""
    rng = np.random.default_rng(seed)
    n = len(words)
    idx = rng.integers(0, n, (n_boot, n))
    w = np.maximum(words[idx].sum(1), 1)
    d = (err_b[idx].sum(1) - err_a[idx].sum(1)) / w
    delta = (err_b.sum() - err_a.sum()) / max(words.sum(), 1)
    p = float(np.mean(d >= 0)) if delta < 0 else float(np.mean(d <= 0))
    return float(delta), (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))), p


# ------------------------------------------------------------------ levels
def active_speech_level(x: np.ndarray, sr: int = S.SR, margin_db: float = 15.9, tau: float = 0.03,
                        hangover: float = 0.2) -> tuple[float, float]:
    """Active speech level in dB re. full-scale RMS (≈ dBov) and the activity factor, following the structure of
    ITU-T P.56 method B (envelope with 30 ms time constant, 200 ms hangover, threshold `margin_db` below the level).
    A simplified implementation for teaching — use the ITU-T reference code (G.191 STL) for compliance work."""
    x = np.asarray(x, float)
    g = np.exp(-1 / (tau * sr))
    env = sps.lfilter([1 - g], [1, -g], sps.lfilter([1 - g], [1, -g], np.abs(x)))
    sq = np.sum(x ** 2)
    if sq <= 0:
        return -np.inf, 0.0
    cands = np.arange(-100, 1, 0.5)            # thresholds c (dB) to test
    best = None
    h = int(hangover * sr)
    for c in cands[::-1]:
        thr = 10 ** (c / 20)
        act = env >= thr
        # hangover: extend activity by h samples
        if h > 0 and act.any():
            idx = np.flatnonzero(act)
            ext = np.zeros(len(x) + h + 1, int)
            np.add.at(ext, idx, 1)
            np.add.at(ext, idx + h + 1, -1)
            act = np.cumsum(ext)[:len(x)] > 0
        n_act = act.sum()
        if n_act == 0:
            continue
        level = 10 * np.log10(sq / n_act)
        diff = level - c
        if best is None or abs(diff - margin_db) < abs(best[2] - margin_db):
            best = (level, n_act / len(x), diff)
        if diff >= margin_db:          # thresholds go from high to low; the difference grows until it crosses
            break
    return float(best[0]), float(best[1])


def normalize_active_level(x: np.ndarray, target_db: float = -26.0, sr: int = S.SR) -> np.ndarray:
    lvl, _ = active_speech_level(x, sr)
    return x * 10 ** ((target_db - lvl) / 20)


# ------------------------------------------------------------------ quality metrics
def stoi(ref: np.ndarray, deg: np.ndarray, sr: int = S.SR, extended: bool = False) -> float | None:
    try:
        from pystoi import stoi as _stoi
    except ImportError:
        return None
    n = min(len(ref), len(deg))
    return float(_stoi(ref[:n], deg[:n], sr, extended=extended))


def pesq_wb(ref: np.ndarray, deg: np.ndarray, sr: int = S.SR) -> float | None:
    """PESQ wideband MOS-LQO (P.862.2, withdrawn by ITU-T in 2024; for comparison with papers only)."""
    try:
        from pesq import pesq as _pesq
    except ImportError:
        return None
    n = min(len(ref), len(deg))
    try:
        return float(_pesq(sr, ref[:n], deg[:n], "wb"))
    except Exception:
        return None


def lsd(ref: np.ndarray, deg: np.ndarray, n_fft: int = 512, hop: int = 128) -> float:
    """Log-spectral distance (dB): RMS over frequency of the log-power difference, averaged over the frames where
    the reference is active (within 40 dB of its loudest frame) — silent frames would dominate otherwise."""
    n = min(len(ref), len(deg))
    A = np.abs(S.stft(ref[:n], n_fft, hop)) ** 2 + 1e-10
    B = np.abs(S.stft(deg[:n], n_fft, hop)) ** 2 + 1e-10
    e = 10 * np.log10(A.sum(1))
    act = e > e.max() - 40
    return float(np.mean(np.sqrt(np.mean((10 * np.log10(A[act] / B[act])) ** 2, axis=1))))


def quality_report(ref: np.ndarray, deg: np.ndarray, sr: int = S.SR) -> dict:
    n = min(len(ref), len(deg))
    r, d = ref[:n], deg[:n]
    out = {"SI-SDR (dB)": S.si_sdr(r, d), "segSNR (dB)": S.seg_snr(r, d), "LSD (dB)": lsd(r, d)}
    s = stoi(r, d, sr)
    if s is not None:
        out["STOI"] = s
        out["ESTOI"] = stoi(r, d, sr, extended=True)
    p = pesq_wb(r, d, sr)
    if p is not None:
        out["PESQ-WB (withdrawn std)"] = p
    return out


# ------------------------------------------------------------------ listening-test statistics
def mos_ci(ratings, conf: float = 0.95) -> tuple[float, float]:
    """(mean, half-width) of the t-interval."""
    r = np.asarray(ratings, float)
    if len(r) < 2:
        return float(r.mean()) if len(r) else float("nan"), float("nan")
    return float(r.mean()), float(stats.t.ppf(0.5 + conf / 2, len(r) - 1) * r.std(ddof=1) / np.sqrt(len(r)))


def bootstrap_mean_ci(values, n_boot: int = 5000, seed: int = 0, conf: float = 0.95) -> tuple[float, float, float]:
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    a = (1 - conf) / 2 * 100
    return float(v.mean()), float(np.percentile(b, a)), float(np.percentile(b, 100 - a))


def listener_level_ci(table: np.ndarray, conf: float = 0.95) -> tuple[float, float]:
    """MOS CI treating listeners as the unit: `table` is (listeners × items) for one condition."""
    return mos_ci(np.nanmean(np.asarray(table, float), axis=1), conf)


def mushra_postscreen(scores: np.ndarray, hidden_ref_col: int, thresh: float = 90.0, max_frac: float = 0.15):
    """Return a boolean mask of listeners to keep: reject those who rate the hidden reference below `thresh` on more
    than `max_frac` of the items. `scores` is (listeners × items × conditions)."""
    hr = scores[:, :, hidden_ref_col]
    return np.mean(hr < thresh, axis=1) <= max_frac
