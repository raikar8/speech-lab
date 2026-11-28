import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from speechprep.figures import render
from speechprep.ui import lab_intro
from speechprep.voiceagent import STAGES_CASCADE, STAGES_E2E, waterfall

lab_intro(24, "Voice-agent latency",
          "The latency a user feels is the time from the end of their speech to the first sound of the reply. In a "
          "**cascade** it is a sum of stages (end-of-turn wait, ASR finalisation, LLM first token, TTS first audio, "
          "buffers); in an **end-to-end speech LLM** it is the turn decision plus the first audio token and codec "
          "decode. Presets below use orders of magnitude from published systems and typical deployments.",
          [("Preset", "a starting point; then adjust each stage."),
           ("Stage sliders", "milliseconds per stage — hover a bar to see what it is.")],
          ["Compare 'cloud cascade (untuned)' with 'cascade, tuned & streaming'. Which stage gave the most?",
           "Set the end-of-turn wait to 150 ms in the tuned cascade: how close to end-to-end does it get?",
           "Look at the comparison table: what do you give up for the end-to-end latency?"])

PRESETS = {
    "Cloud cascade (untuned)": {"End-of-turn wait": 800, "ASR final": 300, "LLM first token": 700, "TTS first audio": 400,
                                "Buffers & network": 250},
    "Cascade, tuned & streaming": {"End-of-turn wait": 300, "ASR final": 80, "LLM first token": 250,
                                   "TTS first audio": 120, "Buffers & network": 60},
    "On-device cascade (phone)": {"End-of-turn wait": 500, "ASR final": 400, "LLM first token": 600,
                                  "TTS first audio": 150, "Buffers & network": 40},
}
E2E = {"Full-duplex model (Moshi-class)": {"Turn decision": 0, "First audio token": 160, "Codec decode": 20,
                                           "Buffers & network": 40},
       "Speech-to-speech API (GPT-4o-class)": {"Turn decision": 150, "First audio token": 250, "Codec decode": 30,
                                               "Buffers & network": 120}}
c1, c2 = st.columns(2)
with c1:
    st.subheader("Cascaded")
    p = st.selectbox("Preset", list(PRESETS), key="va-p1")
    vals = {n: st.slider(n, lo, hi, PRESETS[p][n], key=f"va-c-{p}-{n}", help=d)
            for n, (lo, hi, _, d) in STAGES_CASCADE.items()}
    fig, tot1 = waterfall(vals, STAGES_CASCADE)
    st.plotly_chart(fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10)), width="stretch")
with c2:
    st.subheader("End-to-end")
    q = st.selectbox("Preset", list(E2E), key="va-p2")
    vals2 = {n: st.slider(n, lo, hi, E2E[q][n], key=f"va-e-{q}-{n}", help=d) for n, (lo, hi, _, d) in STAGES_E2E.items()}
    fig, tot2 = waterfall(vals2, STAGES_E2E)
    st.plotly_chart(fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10)), width="stretch")
c1, c2 = st.columns(2)
c1.metric("Cascaded: first audio", f"{tot1:.0f} ms")
c2.metric("End-to-end: first audio", f"{tot2:.0f} ms", f"{tot2 - tot1:+.0f} ms vs cascade", delta_color="inverse")
st.subheader("Compute per second of conversation (rough)")
c1, c2, c3 = st.columns(3)
llm_b = c1.number_input("Cascade LLM size (B params)", 0.5, 70.0, 3.0)
e2e_b = c2.number_input("End-to-end model size (B params)", 0.5, 70.0, 7.0)
frame_hz = c3.number_input("End-to-end frames per second", 1.0, 50.0, 12.5)
talk = st.slider("Fraction of time the agent is speaking", 0.0, 1.0, 0.4)
casc = 0.05 + 3 * (1 - talk) + 2 * llm_b * 3 * talk + 5 * talk
e2e = 2 * e2e_b * frame_hz + 5
fig = go.Figure(go.Bar(x=["cascade (VAD+ASR always, LLM ~3 tok/s while speaking, TTS)", "full-duplex end-to-end"],
                       y=[casc, e2e], text=[f"{casc:.0f}", f"{e2e:.0f}"], textposition="outside"))
st.plotly_chart(fig.update_layout(height=300, yaxis_title="GFLOP per second (approx.)", margin=dict(l=10, r=10, t=30, b=10)),
                width="stretch")
st.caption("A full-duplex model evaluates its full network every frame, listening or speaking; a cascade spends most "
           "compute only while replying.")
render("w24_compare")
render("w24_duplex")
