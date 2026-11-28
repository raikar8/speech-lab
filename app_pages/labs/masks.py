import streamlit as st

from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(13, "Time-frequency masks",
          "Neural enhancement networks usually predict a **mask** M applied to the noisy STFT. Using the *true* clean "
          "and noise signals we can compute the **oracle** masks — the best a perfect network could do with each "
          "target: IBM (binary), IRM (ratio), PSM (phase-sensitive), cIRM (complex: exact). The phase test shows when "
          "keeping the noisy phase becomes the bottleneck.",
          [("SNR / noise", "condition."), ("Mask", "which oracle mask to show and listen to.")],
          ["At 10 dB the IRM is already near-perfect; at −5 dB compare IRM with PSM and cIRM.",
           "Listen to the IBM at low SNR: intelligible but harsh.",
           "In the phase test at −10 dB, which matters more: clean magnitude or clean phase?"])

render("w13_masks")
st.subheader("Does phase matter?")
render("w13_phase")
