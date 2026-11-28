"""
title: Turn-latency analysis for a voice agent (the capstone's log format)
week: 24
day: 3
level: easy
time: 30
tags: python, voice-agent, latency, measurement
core: yes

Each turn is a dict of monotonic timestamps in milliseconds (some may be missing / None):
`speech_end` (true end of user speech, VAD offset minus hangover), `endpoint` (system decided the turn ended),
`asr_done`, `llm_first_token`, `llm_done`, `tts_first_audio`.

* `stage_latencies(turn)` — dict with `"end-of-turn wait" = endpoint − speech_end`, `"ASR" = asr_done − endpoint`,
  `"LLM first token" = llm_first_token − asr_done`, `"TTS first audio" = tts_first_audio − llm_first_token`, and
  `"total" = tts_first_audio − speech_end`. A stage whose timestamps are missing is omitted.
* `summarize(turns, q=(50, 90))` — for every stage name present in any turn, a dict `{"p50": …, "p90": …, "n": …}`
  computed with `np.percentile` over the turns that have that stage.
* `dominant_stage(summary)` — the stage (excluding "total") with the largest p50.
"""
import numpy as np

STAGES = [("end-of-turn wait", "speech_end", "endpoint"), ("ASR", "endpoint", "asr_done"),
          ("LLM first token", "asr_done", "llm_first_token"), ("TTS first audio", "llm_first_token", "tts_first_audio"),
          ("total", "speech_end", "tts_first_audio")]


def stage_latencies(turn):
    out = {}
    for name, a, b in STAGES:
        if turn.get(a) is not None and turn.get(b) is not None:
            out[name] = turn[b] - turn[a]
    return out


def summarize(turns, q=(50, 90)):
    per = [stage_latencies(t) for t in turns]
    names = [n for n, _, _ in STAGES if any(n in p for p in per)]
    res = {}
    for n in names:
        v = [p[n] for p in per if n in p]
        res[n] = {f"p{x}": float(np.percentile(v, x)) for x in q}
        res[n]["n"] = len(v)
    return res


def dominant_stage(summary):
    return max((k for k in summary if k != "total"), key=lambda k: summary[k]["p50"])
