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
    raise NotImplementedError  # TODO: implement


def summarize(turns, q=(50, 90)):
    raise NotImplementedError  # TODO: implement


def dominant_stage(summary):
    raise NotImplementedError  # TODO: implement
