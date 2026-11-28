import streamlit as st

from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(12, "Beamforming & echo cancellation",
          "A microphone array weights and sums channels so sound from the look direction adds coherently. "
          "**Delay-and-sum** is fixed; **MVDR** adapts to the noise field and nulls interferers. Spacing d sets "
          "**spatial aliasing** above c/(2d). **GCC-PHAT** finds the time difference between mics. An **NLMS** "
          "adaptive filter learns the loudspeaker-to-mic echo path and subtracts the echo; double-talk must freeze "
          "adaptation.",
          [("Mics / spacing / frequency / steering", "array geometry and the frequency being examined."),
           ("Interferer direction", "where MVDR should place its null."),
           ("μ", "NLMS step size — speed vs stability."),
           ("Double-talk / freeze", "near-end speech during adaptation, and a perfect double-talk detector.")],
          ["4 mics at 4 cm, 6 kHz: grating lobes appear (aliasing above ~4.3 kHz).",
           "At 300 Hz any small array is nearly omnidirectional — why cars need single-channel NS too.",
           "Turn on double-talk with freeze off: ERLE collapses when the near-end speaks. Then freeze.",
           "In GCC-PHAT, raise RT60 and compare PHAT with plain cross-correlation."])

t1, t2, t3, t4 = st.tabs(["Beam pattern", "MVDR vs DAS", "Echo cancellation", "Localisation"])
with t1:
    render("w12_beam")
with t2:
    render("w12_mvdr")
with t3:
    render("w12_nlms")
with t4:
    render("w12_gcc")
