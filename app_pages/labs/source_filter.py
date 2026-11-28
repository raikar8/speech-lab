import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal as sps

from speechprep import signals as S
from speechprep.figs.base import noise, play, show, spec_fig
from speechprep.ui import lab_intro

lab_intro(3, "Vowel synthesiser & rooms",
          "Voiced speech = a **glottal pulse train** (pitch f0, rich in harmonics) filtered by the **vocal tract**, "
          "whose resonances are the **formants** F1, F2, F3. F1 tracks jaw opening, F2 tongue frontness. Real "
          "recordings add **noise** (SNR) and **reverberation** (RT60).",
          [("F1 / F2 / F3", "formant frequencies in Hz — move the dot around the vowel chart."),
           ("Bandwidths", "how sharp each resonance is; wide = muffled."),
           ("Pitch f0 & vibrato", "source frequency and its 5 Hz wobble."),
           ("Noise & SNR", "background noise type and level relative to the vowel."),
           ("RT60", "reverberation time of the simulated room.")],
          ["Set F1 = 270, F2 = 2290: 'ee'. Then F1 = 300, F2 = 870: 'oo'.",
           "Keep the formants, change pitch from 100 to 250 Hz: same vowel, different voice.",
           "Add car noise at 0 dB: the vowel survives because its energy is above 300 Hz.",
           "Add RT60 = 1 s and listen to the smear."])

c1, c2, c3 = st.columns(3)
f1 = c1.slider("F1 (Hz)", 200, 1000, 730)
f2 = c2.slider("F2 (Hz)", 600, 3000, 1090)
f3 = c3.slider("F3 (Hz)", 1500, 3500, 2440)
c1, c2, c3 = st.columns(3)
bw = c1.slider("Bandwidth scale", 0.5, 4.0, 1.0)
f0 = c2.slider("Pitch f0 (Hz)", 60, 350, 120)
vib = c3.slider("Vibrato depth", 0.0, 0.05, 0.0, step=0.005)
y = S.vowel((f1, f2, f3), f0, 1.2, vibrato=vib, bandwidths=tuple(b * bw for b in S.BANDWIDTHS))
c1, c2, c3 = st.columns(3)
nk = c1.selectbox("Noise", ["none"] + S.NOISE_KINDS)
snr = c2.slider("SNR (dB)", -10, 30, 10)
rt = c3.slider("RT60 (s)", 0.0, 1.5, 0.0, step=0.05)
z = S.reverberate(y, rt)
if nk != "none":
    z, _ = S.mix_at_snr(z, noise(nk, len(z), 3), snr)
c1, c2 = st.columns([2, 1])
with c1:
    show(spec_fig(z, fmax=5000, n_fft=1024, hop=128, title="spectrogram"), 300)
with c2:
    names = list(S.VOWELS)
    fig = go.Figure(go.Scatter(x=[S.VOWELS[n][1] for n in names], y=[S.VOWELS[n][0] for n in names], mode="markers+text",
                               text=names, textposition="top center", marker=dict(size=8, color="gray")))
    fig.add_scatter(x=[f2], y=[f1], mode="markers", marker=dict(size=16, color="crimson"), name="yours")
    show(fig, 300, xaxis_autorange="reversed", yaxis_autorange="reversed", xaxis_title="F2", yaxis_title="F1",
         showlegend=False)
play(z / (np.abs(z).max() + 1e-9) * 0.8, label="your vowel")
