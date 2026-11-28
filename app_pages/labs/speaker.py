import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

from speechprep import dsp
from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(12, "Speaker verification & diarization",
          "Speaker embeddings map an utterance to a vector where same-speaker vectors are close. **Verification** "
          "thresholds the cosine similarity: errors are false accepts and false rejects, summarised by the **EER** and "
          "the **DET curve**. **Diarization** embeds short windows and **clusters** them into speakers; choosing the "
          "number of clusters is part of the problem.",
          [("Separability", "how far apart same- and different-speaker score distributions are."),
           ("Number of clusters", "how many speakers the clustering assumes.")],
          ["Find the separability that gives ~1% EER (modern systems on VoxCeleb).",
           "On the DET curve, read the false-reject rate at 0.1% false accepts — a banking-style operating point.",
           "Set 2 or 4 clusters for a 3-speaker conversation and see how speakers merge or split."])

render("w12_eer")
st.subheader("DET curve")
sep = st.slider("Separability for the DET plot", 0.5, 4.0, 2.0, key="det-sep")
rng = np.random.default_rng(0)
tgt = np.tanh(rng.normal(0.25 * sep, 0.18, 4000))
non = np.tanh(rng.normal(0.0, 0.18, 40000))
ths = np.quantile(np.r_[tgt, non], np.linspace(0.001, 0.999, 300))
frr = np.clip([np.mean(tgt < t) for t in ths], 1e-4, 1 - 1e-4)
far = np.clip([np.mean(non >= t) for t in ths], 1e-4, 1 - 1e-4)
ticks = [0.001, 0.01, 0.05, 0.2, 0.5]
fig = go.Figure(go.Scatter(x=norm.ppf(far), y=norm.ppf(frr)))
fig.update_layout(height=320, xaxis=dict(tickvals=norm.ppf(ticks), ticktext=[f"{t:.1%}" for t in ticks], title="false accept"),
                  yaxis=dict(tickvals=norm.ppf(ticks), ticktext=[f"{t:.1%}" for t in ticks], title="false reject"),
                  margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig, width="stretch")
st.subheader("Diarization by clustering")
render("w12_diarization")
