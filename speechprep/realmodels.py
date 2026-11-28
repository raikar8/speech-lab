"""Evaluation harness for real pretrained models (used by the notebooks in ``notebooks/``).

The notebooks only load a model and wrap it as a plain function — ``audio (float, 16 kHz) -> frame probabilities``,
``-> text`` or ``-> enhanced audio``. Everything that decides the numbers (data mixing, ground truth, metrics,
confidence intervals, timing) lives here, is model-agnostic and is unit-tested, so two models are always compared
with exactly the same procedure.
"""
from __future__ import annotations

import glob
import os
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import dsp as D
from . import evaluation as E
from . import signals as S

SR = 16000
HOP = 160                                         # 10 ms frames for all VAD scoring


# ------------------------------------------------------------------ data
def load_wav_dir(d: str, n: int | None = None, min_s: float = 1.0, seed: int = 0, sr: int = SR) -> list[np.ndarray]:
    """Mono float audio at ``sr`` from every .wav/.flac under ``d`` (shuffled with ``seed``; first ``n`` kept)."""
    import soundfile as sf
    from scipy.signal import resample_poly
    files = sorted(glob.glob(os.path.join(d, "**", "*.wav"), recursive=True)
                   + glob.glob(os.path.join(d, "**", "*.flac"), recursive=True))
    np.random.default_rng(seed).shuffle(files)
    out = []
    for f in files:
        x, fs = sf.read(f, dtype="float64", always_2d=True)
        x = x.mean(1)
        if fs != sr:
            g = np.gcd(fs, sr)
            x = resample_poly(x, sr // g, fs // g)
        if len(x) >= min_s * sr and np.abs(x).max() > 1e-4:
            out.append(x)
        if n is not None and len(out) >= n:
            break
    return out


@dataclass
class Mixture:
    clean: np.ndarray
    noisy: np.ndarray
    snr_db: float
    utt: int


def make_mixtures(clean: list[np.ndarray], noises: list[np.ndarray], snrs=(0, 5, 10, 20), seed: int = 0,
                  pad_s: float = 0.5, level_db: float = -26.0) -> list[Mixture]:
    """Every clean utterance at every SNR, each with a random noise segment. Silence of ``pad_s`` is added on both
    sides so VADs see onsets and offsets. Speech is normalised to ``level_db`` active level (P.56-style, week 18)
    and SNR is measured on the active speech only, as most enhancement papers do."""
    rng = np.random.default_rng(seed)
    out = []
    pad = np.zeros(int(pad_s * SR))
    for u, c in enumerate(clean):
        c = np.concatenate([pad, E.normalize_active_level(c, level_db), pad])
        act = speech_truth(c, hop=1)
        for snr in snrs:
            nz = noises[rng.integers(len(noises))]
            if len(nz) < len(c):
                nz = np.tile(nz, int(np.ceil(len(c) / len(nz))) + 1)
            st = rng.integers(0, len(nz) - len(c) + 1)
            y, _ = S.mix_at_snr(c, nz[st:st + len(c)], snr, act)
            out.append(Mixture(c, y, float(snr), u))
    return out


def speech_truth(clean: np.ndarray, hop: int = HOP, rel_db: float = -40.0, win: int = 400) -> np.ndarray:
    """Ground-truth speech activity from the *clean* signal: frame energy within ``rel_db`` of the utterance's
    loudest frames (95th percentile), closed over 100 ms gaps so stop closures inside words count as speech.
    With ``hop=1`` returns a per-sample mask."""
    e = D.frame_energy_db(np.concatenate([clean, np.zeros(win)]), win, HOP)
    t = e > np.percentile(e, 95) + rel_db
    t = _close_gaps(t, 10)
    if hop == 1:
        m = np.repeat(t, HOP)[:len(clean)]
        return np.pad(m, (0, len(clean) - len(m)))
    n = len(clean) // hop
    return t[:n] if len(t) >= n else np.pad(t, (0, n - len(t)))


def _close_gaps(t: np.ndarray, max_gap: int) -> np.ndarray:
    t = t.copy()
    idx = np.flatnonzero(t)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap:
            t[a:b] = True
    return t


def to_frames(values: np.ndarray, step: int, n_frames: int, hop: int = HOP) -> np.ndarray:
    """Resample a per-chunk score sequence (one value every ``step`` samples, e.g. Silero's 512) to ``hop``-sample
    frames by holding each value over its chunk."""
    centres = (np.arange(n_frames) * hop) // step
    return np.asarray(values, float)[np.minimum(centres, len(values) - 1)]


def librispeech_items(root: str, n: int | None = 200, seed: int = 0, max_s: float = 20.0) -> list["AsrItem"]:
    """Utterances from an extracted LibriSpeech split (e.g. ``LibriSpeech/test-clean``): reads every
    ``*.trans.txt``, picks utterances round-robin across speakers so a small ``n`` still covers many voices."""
    import soundfile as sf
    by_spk: dict[str, list[tuple[str, str]]] = {}
    for tr in sorted(glob.glob(os.path.join(root, "**", "*.trans.txt"), recursive=True)):
        d = os.path.dirname(tr)
        for line in open(tr, encoding="utf-8"):
            key, _, text = line.strip().partition(" ")
            if key:
                by_spk.setdefault(key.split("-")[0], []).append((os.path.join(d, key + ".flac"), text))
    rng = np.random.default_rng(seed)
    for v in by_spk.values():
        rng.shuffle(v)
    order, spks = [], sorted(by_spk)
    while any(by_spk[s] for s in spks) and (n is None or len(order) < n):
        for s_ in spks:
            if by_spk[s_] and (n is None or len(order) < n):
                order.append((s_, *by_spk[s_].pop()))
    items = []
    for spk, path, text in order:
        x, fs = sf.read(path, dtype="float64")
        if fs == SR and len(x) <= max_s * SR:
            items.append(AsrItem(x, text, spk, os.path.basename(path)[:-5]))
    return items


def write_mixtures(mixtures: list[Mixture], out_dir: str) -> list[str]:
    """Write ``noisy/NNNN_snrXX.wav`` and ``clean/…`` (16 kHz, float32) so any external enhancer — e.g. the
    DeepFilterNet CLI in its own environment — can process the noisy folder; score its output with
    :func:`score_folder`."""
    import soundfile as sf
    names = []
    for sub in ("noisy", "clean"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    for i, m in enumerate(mixtures):
        name = f"{i:04d}_snr{int(m.snr_db):02d}.wav"
        sf.write(os.path.join(out_dir, "noisy", name), m.noisy.astype(np.float32), SR, subtype="FLOAT")
        sf.write(os.path.join(out_dir, "clean", name), m.clean.astype(np.float32), SR, subtype="FLOAT")
        names.append(name)
    return names


def folder_system(folder: str, mixtures: list[Mixture]) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a folder of enhanced files (same names as :func:`write_mixtures`, any sample rate) as a 'system' for
    :func:`enhancement_benchmark`. Output is resampled to 16 kHz; delay is removed by ``align``."""
    import soundfile as sf
    from scipy.signal import resample_poly
    by_id = {id(m.noisy): i for i, m in enumerate(mixtures)}

    def run(x):
        i = by_id[id(x)]
        base = f"{i:04d}_snr{int(mixtures[i].snr_db):02d}"
        cands = glob.glob(os.path.join(folder, base + "*.wav"))
        if not cands:
            raise FileNotFoundError(f"no enhanced file for {base} in {folder}")
        y, fs = sf.read(cands[0], dtype="float64", always_2d=True)
        y = y.mean(1)
        if fs != SR:
            g = np.gcd(fs, SR)
            y = resample_poly(y, SR // g, fs // g)
        return y
    return run


# ------------------------------------------------------------------ timing
def timed(fn: Callable, x):
    t = time.perf_counter()
    y = fn(x)
    return y, time.perf_counter() - t


# ------------------------------------------------------------------ VAD
def vad_benchmark(mixtures: list[Mixture], detectors: dict[str, Callable[[np.ndarray], np.ndarray]],
                  threshold: float | dict[str, float] = 0.5) -> tuple[pd.DataFrame, dict]:
    """Each detector maps audio → per-10 ms-frame speech score. Returns a table per detector and SNR (frame F1,
    miss and false-alarm rate at ``threshold``, ROC AUC, RTF) and the pooled ROC curves per detector."""
    rows, pooled = [], {k: ([], []) for k in detectors}
    for name, fn in detectors.items():
        th = threshold[name] if isinstance(threshold, dict) else threshold
        for m in mixtures:
            score, dt = timed(fn, m.noisy)
            truth = speech_truth(m.clean)
            n = min(len(score), len(truth))
            s, t = np.asarray(score[:n], float), truth[:n]
            met = D.frame_metrics(s >= th, t)
            rows.append({"detector": name, "snr_db": m.snr_db, "f1": met["f1"], "miss": met["miss"],
                         "false_alarm": met["false_alarm"], "auc": auc(s, t), "rtf": dt / (len(m.noisy) / SR)})
            pooled[name][0].append(s)
            pooled[name][1].append(t)
    df = pd.DataFrame(rows).groupby(["detector", "snr_db"], as_index=False).mean(numeric_only=True)
    curves = {k: D.roc(np.concatenate(v[0]), np.concatenate(v[1]), 80) for k, v in pooled.items()}
    return df, curves


def auc(scores: np.ndarray, truth: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum (Mann–Whitney) statistic; ties count one half."""
    from scipy.stats import rankdata
    t = np.asarray(truth, bool)
    n1, n0 = t.sum(), (~t).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def classical_detectors() -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """The course's own detectors as scores on the same 10 ms grid (weeks 6–7)."""
    def energy(x):
        e = D.frame_energy_db(x, 400, HOP)
        return 1 / (1 + np.exp(-(e - (np.percentile(e, 10) + 6)) / 2))   # soft version of energy_vad's threshold

    def sohn(x):
        llr = D.sohn_llr(x, 512, HOP)
        return 1 / (1 + np.exp(-(llr - 0.4) * 4))
    return {"energy (week 6)": energy, "Sohn LLR (week 6)": sohn}


# ------------------------------------------------------------------ ASR
@dataclass
class AsrItem:
    audio: np.ndarray
    ref: str
    speaker: str = ""
    key: str = ""


def asr_benchmark(items: list[AsrItem], systems: dict[str, Callable[[np.ndarray], str]], n_boot: int = 2000):
    """Run every system on every item. Returns (summary table, per-system WerResult, hypotheses). The CI resamples
    speakers when speaker labels are given (utterances of one speaker are not independent — week 18)."""
    hyps, res, rows = {}, {}, []
    spk = [it.speaker for it in items] if all(it.speaker for it in items) else None
    for name, fn in systems.items():
        out, total_t = [], 0.0
        for it in items:
            h, dt = timed(fn, it.audio)
            out.append(str(h))
            total_t += dt
        hyps[name] = out
        r = E.wer_report([it.ref for it in items], out, n_boot=n_boot, speakers=spk)
        res[name] = r
        dur = sum(len(it.audio) for it in items) / SR
        rows.append({"system": name, "WER %": 100 * r.wer, "95% CI": f"{100 * r.ci[0]:.1f}–{100 * r.ci[1]:.1f}",
                     "sub": r.sub, "del": r.dele, "ins": r.ins, "words": r.n_words, "RTF": total_t / dur})
    return pd.DataFrame(rows), res, hyps


def compare_asr(res: dict, a: str, b: str) -> dict:
    """Paired bootstrap of system b against system a on the same utterances."""
    ra, rb = res[a], res[b]
    d, ci, p = E.paired_bootstrap(ra.per_utt_errors, rb.per_utt_errors, ra.per_utt_words)
    return {"delta WER (b−a) %": 100 * d, "95% CI": (100 * ci[0], 100 * ci[1]), "p": p}


# ------------------------------------------------------------------ enhancement
def enhancement_benchmark(mixtures: list[Mixture], systems: dict[str, Callable[[np.ndarray], np.ndarray]],
                          include_noisy: bool = True) -> pd.DataFrame:
    """Each system maps noisy 16 kHz audio → enhanced 16 kHz audio of (about) the same length. Reports the means of
    ``evaluation.quality_report`` per system and SNR, plus RTF. Systems with internal delay should compensate it;
    SI-SDR is very sensitive to even a few samples of misalignment, so ``align`` is applied to every output."""
    allsys = ({"noisy (unprocessed)": lambda x: x} if include_noisy else {}) | systems
    rows = []
    for name, fn in allsys.items():
        for m in mixtures:
            y, dt = timed(fn, m.noisy)
            y = align(m.clean, np.asarray(y, float))
            r = E.quality_report(m.clean, y)
            r.update(system=name, snr_db=m.snr_db, rtf=dt / (len(m.noisy) / SR))
            rows.append(r)
    return pd.DataFrame(rows).groupby(["system", "snr_db"], as_index=False).mean(numeric_only=True)


def align(ref: np.ndarray, y: np.ndarray, max_lag: int = 960) -> np.ndarray:
    """Shift ``y`` by the integer lag (|lag| ≤ max_lag samples) that maximises its cross-correlation with ``ref``
    and trim/pad to ``len(ref)``."""
    from scipy.signal import correlate
    n = len(ref)
    y = np.pad(y, (0, max(0, n - len(y))))[: n + max_lag]
    c = correlate(y[:n], ref, mode="full", method="fft")
    mid = n - 1
    lags = np.arange(-max_lag, max_lag + 1)
    lag = lags[np.argmax(c[mid + lags])]
    if lag > 0:
        y = y[lag:]
    elif lag < 0:
        y = np.concatenate([np.zeros(-lag), y])
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def course_enhancers() -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """The course's classical suppressors (week 13) and the capstone's neural one, if a trained model exists."""
    out = {"Wiener DD (week 13)": lambda x: D.enhance(x, "wiener"),
           "MMSE-STSA (week 13)": lambda x: D.enhance(x, "mmse")}
    from pathlib import Path
    pt = Path(__file__).resolve().parents[1] / "android" / "models" / "neural_ns" / "neural_ns.pt"
    if pt.exists():
        import torch
        from . import neural_ns as N
        model = N.make_model()
        model.load_state_dict(torch.load(pt, map_location="cpu"))
        model.eval()
        out["capstone neural NS (week 26)"] = lambda x: N.enhance_offline(model, x)
    return out
