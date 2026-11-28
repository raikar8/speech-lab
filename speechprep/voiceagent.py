"""Shared model of voice-agent latency and the cascaded vs end-to-end comparison (figures, lab, compare page,
capstone analysis)."""
from __future__ import annotations

import plotly.graph_objects as go

# stage -> (min ms, max ms, default ms, what it is)
STAGES_CASCADE = {
    "End-of-turn wait": (0, 1500, 500, "VAD minimum silence / end-of-turn model decision after the user stops"),
    "ASR final": (10, 800, 150, "time for the streaming recogniser to finalise the last words after the endpoint"),
    "LLM first token": (30, 2000, 350, "time-to-first-token of the language model (prefill of history + transcript)"),
    "TTS first audio": (20, 800, 150, "time until the TTS produces its first playable chunk"),
    "Buffers & network": (0, 500, 80, "audio I/O buffers, jitter buffers, network round trips if any stage is remote"),
}
STAGES_E2E = {
    "Turn decision": (0, 1500, 200, "VAD/end-of-turn logic, or the model's own decision in full-duplex systems"),
    "First audio token": (30, 1500, 200, "prefill + first speech-token generation of the speech LLM"),
    "Codec decode": (5, 300, 40, "decode the first speech tokens to a waveform chunk (vocoder/codec decoder)"),
    "Buffers & network": (0, 500, 80, "audio I/O buffers, jitter buffers, network"),
}

COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2"]


def waterfall(vals: dict[str, float], stages: dict | None = None, title: str = "") -> tuple[go.Figure, float]:
    """Horizontal waterfall of stage latencies (ms). Returns (figure, total)."""
    fig = go.Figure()
    start = 0.0
    for i, (name, v) in enumerate(vals.items()):
        fig.add_bar(y=[name], x=[v], base=[start], orientation="h", marker_color=COLORS[i % len(COLORS)],
                    name=name, text=[f"{v:.0f} ms"], textposition="inside",
                    hovertext=(stages or {}).get(name, (0, 0, 0, ""))[3])
        start += v
    fig.add_vline(x=200, line_dash="dot", annotation_text="~200 ms human turn gap")
    fig.update_layout(barmode="stack", showlegend=False, xaxis_title="ms after the user stops speaking",
                      yaxis_autorange="reversed", title=title)
    return fig, start


# Dimension, cascaded, end-to-end. Statements are qualitative; the Compare page cites the evidence.
COMPARISON = [
    ["Latency to first audio", "Sum of stages; 0.5–1.5 s typical, ~0.3–0.6 s with aggressive streaming and fast "
     "end-of-turn models", "One model; reported 160–320 ms class figures (Moshi, GPT-4o) — but only with fast turn "
     "decisions"],
    ["Turn-taking", "Explicit VAD + endpoint/EOT model; barge-in by extra logic; no backchannels",
     "Full-duplex models listen while speaking: overlap, backchannels, interruptions are modelled"],
    ["Answer quality / reasoning", "Inherits the full text LLM; VoiceBench found ASR + LLM pipelines ahead of end-to-end models, and "
     "WildSpeech-Bench found a naive pipeline comparable to several of them (but behind the best omni models)", "Usually weaker reasoning and knowledge at equal size; "
     "gap narrowing in 2025–26 omni models"],
    ["Robustness to accents/noise", "Depends on ASR; pipelines were more robust to input variations in VoiceBench",
     "Can use acoustic detail directly, but less robust in published comparisons"],
    ["Paralinguistics (emotion, tone, laughter)", "Lost at the ASR text bottleneck unless added as tags",
     "Kept end to end: can hear and express emotion, prosody, non-speech sounds"],
    ["Controllability & safety", "Text in the middle: easy to log, filter, call tools, apply guardrails, swap LLMs",
     "Harder to inspect and constrain; tool use and safety filters operate on internal text streams if available"],
    ["Compute", "Three smaller models; ASR and TTS cheap relative to the LLM; each can run where it fits "
     "(on device / server)", "One large model running every audio frame (full-duplex) — continuous compute even "
     "while listening"],
    ["Memory on device", "ASR (20–600 M) + LLM (1–8 B, int4) + TTS (20–500 M) — can be split or swapped",
     "Typically 3–10 B+ parameters plus codec; hard to fit on phones in 2026 except small omni models"],
    ["Engineering", "Mature, modular, debuggable; error propagation between stages", "Fewer moving parts; harder to "
     "debug, needs paired speech data, less mature tooling"],
    ["Languages & voices", "Mix any ASR, LLM and TTS (voice cloning, many languages)", "Limited to the languages and "
     "voices the model was trained to produce"],
]
