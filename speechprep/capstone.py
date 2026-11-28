"""Analysis of the Pocket Voice Agent's turns.csv / perf.csv (same stage definitions as exercise w18_latency_log)."""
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
                     "reply": "example"})
        t = tts + rng.uniform(3000, 6000)
    df = pd.DataFrame(rows)
    return load_turns(df.to_csv(index=False).encode())
