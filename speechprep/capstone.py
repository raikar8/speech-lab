"""Analysis of the Pocket Voice Agent's turns.csv / perf.csv (same stage definitions as exercise w24_latency_log)."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

STAGES = [("end-of-turn wait", "speech_end", "endpoint"), ("ASR", "endpoint", "asr_done"),
          ("LLM first token", "asr_done", "llm_first_token"), ("TTS first audio", "llm_first_token", "tts_first_audio")]


def load_turns(data: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(data))
    for name, a, b in STAGES + [("total", "speech_end", "tts_first_audio")]:
        if a in df and b in df:
            df[name] = df[b] - df[a]
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in [s[0] for s in STAGES] + ["total"]:
        if name in df and df[name].notna().any():
            v = df[name].dropna()
            rows.append({"stage": name, "p50 ms": v.median(), "p90 ms": np.percentile(v, 90), "n": len(v)})
    return pd.DataFrame(rows)


def example_turns(seed: int = 0, n: int = 10) -> pd.DataFrame:
    """Synthetic example data (clearly labelled in the UI) so the page is explorable before you have a phone log."""
    rng = np.random.default_rng(seed)
    rows, t = [], 1000.0
    for i in range(n):
        dur = rng.uniform(1200, 3000)
        se = t + dur
        ep = se + 700 + rng.normal(30, 15)
        asr = ep + dur * rng.uniform(0.15, 0.3)
        ft = asr + rng.uniform(250, 700)
        tts = ft + rng.uniform(80, 200)
        rows.append({"turn": i + 1, "speech_start": t, "speech_end": se, "endpoint": ep, "asr_done": asr,
                     "llm_first_token": ft, "llm_done": ft + rng.uniform(300, 1500), "tts_first_audio": tts,
                     "audio_ms": dur + 500, "asr_ms": asr - ep, "asr_rtf": (asr - ep) / (dur + 500), "llm_tokens": 20,
                     "ns_on": 1, "platform_fx": 0, "timeout_ms": 700, "llm_backend": "example", "transcript": "example",
                     "reply": "example", "ns_type": "wiener" if i % 2 == 0 else "neural"})
        t = tts + rng.uniform(3000, 6000)
    df = pd.DataFrame(rows)
    return load_turns(df.to_csv(index=False).encode())


def ab_summary(df: pd.DataFrame, refs: list[str] | None = None) -> pd.DataFrame:
    """Capstone 2: per noise-suppressor type (ns_type), turn count, median ASR time and RTF, and — when references are
    given (one per turn, in order) — corpus WER with the speechprep evaluation normaliser."""
    if "ns_type" not in df:
        return pd.DataFrame()
    from .evaluation import wer_report
    rows = []
    for name, g in df.groupby(df["ns_type"].fillna("unknown")):
        r = {"ns_type": name, "turns": len(g), "ASR median ms": g["ASR"].median() if "ASR" in g else np.nan,
             "ASR RTF median": g["asr_rtf"].median() if "asr_rtf" in g else np.nan}
        if refs:
            idx = [i for i in g.index if i < len(refs)]
            if idx:
                w = wer_report([refs[i] for i in idx], [str(df.loc[i, "transcript"]) for i in idx], n_boot=500)
                r["WER %"] = 100 * w.wer
                r["95% CI"] = f"{100 * w.ci[0]:.1f}–{100 * w.ci[1]:.1f}"
        rows.append(r)
    return pd.DataFrame(rows)


def snr_estimate_db(x: np.ndarray, sr: int = 16000) -> float:
    """Blind SNR estimate for A/B renders without a clean reference: 95th minus 10th percentile of 20 ms frame
    energies (speech peaks vs noise floor). Crude, but comparable between renders of the same utterance."""
    n = 320
    f = np.asarray(x, float)[: len(x) // n * n].reshape(-1, n)
    e = 10 * np.log10(np.mean(f ** 2, axis=1) + 1e-12)
    return float(np.percentile(e, 95) - np.percentile(e, 10)) if len(e) > 5 else float("nan")
