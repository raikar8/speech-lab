import streamlit as st

from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(25, "Embedded budget calculator",
          "Real-time = every block finishes before its deadline. Latency = frame + look-ahead + compute + I/O "
          "buffering (+ decision logic). Utilisation = compute/hop must stay well below 1, and the **tail** (rare slow "
          "blocks) causes glitches. Memory = weights × bits/8 + activations + state; compute in MAC/s vs what the chip "
          "sustains.",
          [("Frame / hop / look-ahead / compute / I/O", "the latency terms of one stage."),
           ("Mean, jitter, slack", "deadline-miss simulation."),
           ("Model / bits / GMAC/s", "fit check.")],
          ["Find a hearing-aid configuration under 8 ms total.",
           "In the jitter sim, set mean 6 ms and jitter 2 ms: how much slack removes the misses? What does it cost?",
           "Check whether Whisper-tiny int8 fits a target with 5 GMAC/s.",
           "Use the chip table to choose hardware for an always-on wake word."])

t1, t2, t3, t4 = st.tabs(["Latency terms", "Deadlines & jitter", "Will it fit?", "Hardware classes"])
with t1:
    render("w25_latency_terms")
with t2:
    render("w25_jitter")
with t3:
    render("w25_fit")
with t4:
    render("w25_chips")
