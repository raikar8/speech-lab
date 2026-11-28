"""Figures (filled in below)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .. import signals as S
from .base import heat, k, noise, play, show, spec_fig, utterance, viz, wave_fig  # noqa: F401

import pandas as pd


@viz("w23_tokens")
def w23_tokens():
    st.markdown("**How many LLM tokens does audio cost?** Encoder frame rate × adapter downsampling.")
    c1, c2, c3 = st.columns(3)
    secs = c1.slider("Audio (s)", 1, 600, 30, key=k("w17t-s"))
    enc = c2.selectbox("Encoder output rate", ["Whisper-style encoder (50 Hz)", "Conformer 8× (12.5 Hz)",
                                               "Mimi codec (12.5 Hz × 8 codebooks)"], key=k("w17t-e"))
    ds = c3.select_slider("Adapter downsampling", [1, 2, 4, 5, 8], 4, key=k("w17t-d"))
    rate = {"Whisper-style encoder (50 Hz)": 50, "Conformer 8× (12.5 Hz)": 12.5,
            "Mimi codec (12.5 Hz × 8 codebooks)": 12.5}[enc]
    per_s = rate / ds
    toks = secs * per_s
    text = secs * 3.0
    c1, c2, c3 = st.columns(3)
    c1.metric("Audio tokens into the LLM", f"{toks:,.0f}", f"{per_s:.1f} per second", delta_color="off")
    c2.metric("Transcript would be", f"{text:,.0f} text tokens", "~3 tokens/s of speech", delta_color="off")
    c3.metric("Ratio", f"{toks / text:.1f}×")
    st.caption("Qwen2-Audio, for example, pools its Whisper-style encoder to ~25 audio tokens per second; listening is "
               "several times more expensive than reading the transcript, and attention cost grows with the square "
               "of context length. That's why adapters downsample aggressively and long audio is chunked.")


@viz("w23_delay")
def w23_delay():
    st.markdown("**Predicting several codebooks per frame.** How audio LMs lay out RVQ tokens in time.")
    pat = st.radio("Pattern", ["flatten (one token per step)", "parallel (all codebooks at once)",
                               "delay (codebook q shifted by q steps)"], key=k("w17d-p"))
    Q, T = 4, 8
    grid = np.full((Q, T * Q if pat.startswith("flatten") else T + Q - 1), np.nan)
    text = np.full(grid.shape, "", dtype=object)
    for t in range(T):
        for q in range(Q):
            if pat.startswith("flatten"):
                c = t * Q + q
            elif pat.startswith("parallel"):
                c = t
            else:
                c = t + q
            grid[q, c] = t
            text[q, c] = f"t{t}"
    fig = go.Figure(go.Heatmap(z=grid, text=text, texttemplate="%{text}", colorscale="Viridis", showscale=False))
    show(fig, 220, xaxis_title="generation step", yaxis_title="codebook", yaxis_autorange="reversed")
    steps = grid.shape[1]
    st.caption(f"{steps} steps for {T} frames. Flattening is exact but {Q}× slower; parallel is fast but ignores "
               "dependencies between codebooks; the delay pattern (MusicGen; Moshi uses a variant with a small "
               "transformer over codebooks per frame) lets codebook q condition on coarser codebooks of the same frame "
               "at almost parallel speed.")


@viz("w24_waterfall")
def w24_waterfall():
    from ..voiceagent import STAGES_CASCADE, STAGES_E2E, waterfall
    st.markdown("**From end of user speech to first audio of the reply.** Adjust each stage.")
    arch = st.radio("Architecture", ["Cascaded (VAD → ASR → LLM → TTS)", "End-to-end speech LLM"], horizontal=True,
                    key=k("w18w-a"))
    stages = STAGES_CASCADE if arch.startswith("Cascaded") else STAGES_E2E
    vals = {}
    cols = st.columns(len(stages))
    for c, (name, (lo, hi, dflt, _)) in zip(cols, stages.items()):
        vals[name] = c.slider(name, lo, hi, dflt, key=k(f"w18w-{arch[:3]}-{name}"))
    fig, total = waterfall(vals, stages)
    show(fig, 300)
    st.caption(f"Total ≈ **{total} ms** to first audio. Human turn gaps average ~200 ms; above ~1 s conversations "
               "feel laggy. Streaming every stage (partial ASR, LLM first token, chunked TTS) is what makes cascades "
               "competitive.")


@viz("w24_duplex")
def w24_duplex():
    st.markdown("**Half-duplex vs full-duplex.** Who is allowed to make sound when?")
    fig = go.Figure()
    rows = {"Half-duplex — user": [(0, 2.2), (4.6, 5.6)], "Half-duplex — agent": [(3.0, 4.6), (6.4, 8.0)],
            "Full-duplex — user": [(0, 2.2), (3.6, 3.9), (4.6, 5.6)],
            "Full-duplex — agent": [(2.35, 4.6), (5.75, 8.0)]}
    notes = {"Full-duplex — user": [(3.6, "'mm-hm' (backchannel)"), (4.6, "interrupts")],
             "Half-duplex — agent": [(3.0, "waits for silence timeout")]}
    for yi, (name, segs) in enumerate(rows.items()):
        for a, b in segs:
            fig.add_shape(type="rect", x0=a, x1=b, y0=yi - 0.35, y1=yi + 0.35,
                          fillcolor="#4c78a8" if "user" in name else "#f58518", line_width=0)
        for x, txt in notes.get(name, []):
            fig.add_annotation(x=x, y=yi + 0.45, text=txt, showarrow=False, font=dict(size=10))
    show(fig, 260, xaxis_title="time (s)", yaxis=dict(tickvals=list(range(4)), ticktext=list(rows)), xaxis_range=[0, 8.2])
    st.caption("Half-duplex systems take turns via VAD/endpointing: they wait, can't backchannel, and handle barge-in "
               "with extra logic. Full-duplex models (Moshi-style) listen and speak at every frame, so overlaps, "
               "backchannels and interruptions are part of the model.")


@viz("w24_compare")
def w24_compare():
    from ..voiceagent import COMPARISON
    st.dataframe(pd.DataFrame(COMPARISON, columns=["Dimension", "Cascaded VAD → ASR → LLM → TTS",
                                                   "End-to-end speech LLM"]), hide_index=True, width="stretch")
