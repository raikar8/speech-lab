import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal as sps

from speechprep import signals as S
from speechprep.figs.base import play, show, utterance
from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(20, "Fixed point & int8",
          "Q15 numbers are 16-bit integers read as fractions in [−1, 1). A Q15 FIR filter multiplies Q15 samples by "
          "Q15 coefficients into a wide accumulator, then rounds, shifts and **saturates** back to Q15. Too few bits "
          "add noise; no saturation turns overflows into loud clicks. For neural networks, int8 weights with "
          "**per-channel** scales keep accuracy.",
          [("Coefficient / data bits", "fractional precision of the filter taps and samples."),
           ("Gain", "drives the filter into overflow."),
           ("Saturate", "clip on overflow instead of wrapping around.")],
          ["Low-pass speech at 16/16 bits: identical to float. Drop coefficients to 8 bits.",
           "Raise the gain to 2.5 with saturation off: hear the wrap-around clicks. Turn saturation on.",
           "In the biquad tab, find the bit depth where the 50 Hz notch becomes unstable/wrong."])

x, _, _ = utterance(3.0, 71)
c1, c2, c3, c4 = st.columns(4)
cb = c1.slider("Coefficient bits", 4, 16, 15)
db = c2.slider("Data bits", 4, 16, 15)
gain = c3.slider("Gain", 0.5, 4.0, 1.0)
sat = c4.toggle("Saturate", value=True)
h = sps.firwin(63, 3000, fs=S.SR) * gain
ref = sps.lfilter(h, [1], x)
qc = np.round(h * 2 ** cb).astype(np.int64)
qx = np.round(np.clip(x, -1, 1 - 2 ** -db) * 2 ** db).astype(np.int64)
acc = np.convolve(qx, qc)[:len(x)]
y = (acc + (1 << (cb - 1))) >> cb
lim = 2 ** db
y = np.clip(y, -lim, lim - 1) if sat else ((y + lim) % (2 * lim)) - lim
yf = y / 2 ** db
c1, c2 = st.columns(2)
play(np.clip(ref, -1, 1), label="float filter output (clipped for playback)", where=c1)
play(yf, label="fixed-point output", where=c2)
st.metric("Fixed-point vs float SNR", f"{S.snr_db(np.clip(ref, -1, 1), yf):.1f} dB")
t1, t2 = st.tabs(["Biquad coefficient quantisation", "int8 per-tensor vs per-channel"])
with t1:
    render("w19_q15_biquad")
with t2:
    render("w20_quant")
