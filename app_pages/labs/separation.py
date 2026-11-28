import streamlit as st

from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(16, "Separation & generative enhancement",
          "Separating two talkers raises the **permutation problem**: outputs have no natural order, so training "
          "uses **permutation-invariant** losses. When degradation destroys information, a regression model predicts "
          "the **average** of plausible answers (blurry); **generative** models (diffusion, flow matching, codec LMs) "
          "sample one plausible answer — sharper, but they may hallucinate.",
          [("Swap", "whether the network's outputs come out in the other order."),
           ("Ambiguity", "how different the plausible clean signals are."),
           ("Reverse steps", "how far the diffusion sampler has run.")],
          ["Swap the outputs: the fixed-order loss is terrible though the separation is fine; PIT isn't fooled.",
           "Raise ambiguity: the regression line moves into empty space between the modes.",
           "Run diffusion for 5, 15, 50 steps: the samples gather on the data modes."])

t1, t2, t3 = st.tabs(["Permutation-invariant training", "Regression vs generative", "Diffusion in 2-D"])
with t1:
    render("w16_pit")
with t2:
    render("w16_blur")
with t3:
    render("w16_diffusion")
