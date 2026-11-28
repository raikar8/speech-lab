import streamlit as st

from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(20, "Vocoders & phase",
          "Acoustic models predict magnitude-like features (mel spectrograms) without phase. **Griffin–Lim** invents a "
          "consistent phase iteratively; neural vocoders learn to generate the waveform. Non-autoregressive TTS "
          "predicts **durations** and expands phoneme states with a **length regulator**; training durations can come "
          "from **monotonic alignment search**. **μ-law** quantisation made sample-level generation a classification "
          "problem (WaveNet).",
          [("Iterations", "Griffin–Lim iterations."), ("Speaking rate α", "scales all durations."),
           ("Likelihood noise", "how ambiguous the alignment evidence is for MAS.")],
          ["Griffin–Lim with 0, 4 and 64 iterations — at what point does it stop improving?",
           "Speak at α = 2: how many frames does the utterance become?",
           "Raise the MAS noise until the recovered durations go wrong."])

t1, t2, t3, t4 = st.tabs(["Griffin–Lim", "Length regulator", "Monotonic alignment search", "μ-law"])
with t1:
    render("w20_griffin")
with t2:
    render("w20_length_regulator")
with t3:
    render("w20_mas")
with t4:
    render("w20_mulaw")
