import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from speechprep import dsp
from speechprep import signals as S
from speechprep.figs.base import noise, play, show, utterance
from speechprep.ui import lab_intro

lab_intro(6, "Classical VAD",
          "Three classical detectors on the same noisy utterance: **energy** (frame dB vs an adaptive noise floor + "
          "margin), **energy + zero-crossing rate** (also accept quiet, high-ZCR frames — fricatives), and **Sohn's "
          "likelihood-ratio test** (per-bin SNR-weighted evidence, with noise tracking). Ground truth comes from the "
          "synthesiser, so we can score frames exactly.",
          [("Noise type / SNR", "the condition under test."),
           ("Energy margin", "dB above the 10th-percentile frame energy needed to call speech."),
           ("ZCR threshold", "fraction of sign changes per sample above which a quiet frame counts as a fricative."),
           ("Sohn threshold", "mean log-likelihood ratio needed to call speech."),
           ("Hangover", "frames (10 ms) to keep 'speech' after it ends.")],
          ["White noise at 20 dB: all three work. Babble at 5 dB: all of them struggle — compare false-alarm rates.",
           "Car or pink noise at 0 dB and −5 dB: Sohn degrades far less than energy — why? (per-bin SNR weighting). With white noise, energy is already good.",
           "Increase hangover until misses stop falling: what happens to false alarms?",
           "Look at the ROC tab: which detector dominates across thresholds?"])

c1, c2, c3 = st.columns(3)
kind = c1.selectbox("Noise", S.NOISE_KINDS, index=3)
snr = c2.slider("SNR (dB)", -5, 30, 5)
seed = c3.number_input("Utterance seed", 0, 99, 7)
x, mask, _ = utterance(5.0, int(seed))
y, _ = S.mix_at_snr(x, noise(kind, len(x), int(seed) + 1), snr, mask)
truth = S.frame_labels(mask, 400, 160)
c1, c2, c3, c4 = st.columns(4)
margin = c1.slider("Energy margin (dB)", 0.0, 20.0, 8.0)
zth = c2.slider("ZCR threshold", 0.05, 0.6, 0.3)
lth = c3.slider("Sohn threshold", 0.0, 3.0, 0.4)
hang = c4.slider("Hangover (frames)", 0, 30, 5)
dec_e, e, th = dsp.energy_vad(y, margin_db=margin)
z = dsp.zero_crossing_rate(y)
dec_z = dec_e | ((z > zth) & (e > th - 10))
llr = dsp.sohn_llr(y)
n = min(len(truth), len(dec_e), len(llr))
dec_s = llr[:n] > lth
decs = {"energy": dsp.hangover(dec_e[:n], hang), "energy + ZCR": dsp.hangover(dec_z[:n], hang),
        "Sohn LR": dsp.hangover(dec_s, hang)}
t = np.arange(n) * 160 / S.SR
tab1, tab2 = st.tabs(["Decisions", "ROC"])
with tab1:
    fig = go.Figure()
    fig.add_scatter(x=t, y=truth[:n] * 3.3, fill="tozeroy", line=dict(width=0), fillcolor="rgba(0,160,80,0.15)",
                    name="true speech")
    for i, (name, d) in enumerate(decs.items()):
        fig.add_scatter(x=t, y=d * 0.8 + i, line_shape="hv", name=name)
    show(fig, 280, xaxis_title="time (s)", yaxis=dict(showticklabels=False))
    rows = [{"detector": nme, **{kk: f"{v:.0%}" if kk != "f1" else f"{v:.2f}" for kk, v in dsp.frame_metrics(d, truth).items()}}
            for nme, d in decs.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
with tab2:
    fig = go.Figure()
    for name, sc in [("energy", e[:n]), ("Sohn LR", llr[:n])]:
        fa, hit, _ = dsp.roc(sc, truth[:n])
        fig.add_scatter(x=fa, y=hit, name=name)
    show(fig, 320, xaxis_title="false-alarm rate", yaxis_title="hit rate")
play(y / np.abs(y).max() * 0.8, label="the noisy input")
