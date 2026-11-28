import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal as sps

from speechprep import signals as S
from speechprep.figs.base import audio_source, play, show, spec_fig
from speechprep.ui import lab_intro

lab_intro(1, "Sampling, aliasing & bit depth",
          "A digital signal is a list of numbers taken **fs times per second** (sampling), each rounded to one of "
          "**2ᵇ levels** (quantisation). Frequencies above **fs/2** (the Nyquist frequency) cannot be represented: "
          "they fold back as false lower frequencies (**aliasing**) unless a low-pass filter removes them first. Each "
          "bit of resolution buys about **6 dB** of signal-to-noise ratio.",
          [("Signal", "a rising tone sweep (chirp) makes aliasing obvious; speech shows what you lose in practice."),
           ("Target sample rate", "the rate we convert to. 8 kHz = telephone, 16 kHz = speech-model standard."),
           ("Anti-aliasing filter", "on: proper resampling (polyphase low-pass, like a real ADC/resampler). Off: just "
            "keep every k-th sample — what naive code does."),
           ("Bit depth", "levels per sample. 16 bits ≈ 98 dB SNR, 8 bits ≈ 50 dB, 4 bits is very noisy.")],
          ["Pick the chirp, 8 kHz, filter OFF: watch the sweep 'bounce' back down in the spectrogram above 4 kHz.",
           "Turn the filter ON: the sweep simply stops at 4 kHz — that's what you want.",
           "Use speech at 8 kHz and listen for the missing 's' sounds.",
           "Lower the bit depth to 6 and 4 and compare the measured SNR with 6.02·b + 1.76."])

kind = st.radio("Signal", ["Chirp 100 Hz → 8 kHz", "Speech"], horizontal=True)
if kind.startswith("Chirp"):
    t = np.arange(3 * S.SR) / S.SR
    x = 0.5 * sps.chirp(t, 100, 3, 7900)
else:
    x, _, _ = audio_source("lab-samp", 3.0, 1)
c1, c2, c3 = st.columns(3)
target = c1.select_slider("Target sample rate (Hz)", [4000, 8000, 16000], 8000)
aa = c2.toggle("Anti-aliasing filter", value=False)
bits = c3.slider("Bit depth", 2, 16, 16)
k = S.SR // target
y = sps.resample_poly(x, 1, k) if aa else x[::k]
step = 2 / 2 ** bits
yq = np.clip(np.round(y / step) * step, -1, 1 - step)
c1, c2 = st.columns(2)
with c1:
    show(spec_fig(x, title="original (16 kHz)", fmax=8000), 260)
    play(x, label="original")
with c2:
    show(spec_fig(yq, sr=target, n_fft=256, hop=64, title=f"{target} Hz, {bits}-bit, filter {'on' if aa else 'off'}"), 260)
    play(yq, sr=target, label="converted")
ref = sps.resample_poly(x, 1, k)
st.metric("Quantisation SNR", f"{S.snr_db(y, yq):.1f} dB", f"rule of thumb {6.02 * bits + 1.76:.1f} dB (full-scale sine)",
          delta_color="off")
st.caption(f"Nyquist frequency of the target: {target // 2} Hz. Data rate: {target * bits / 1000:.0f} kbit/s "
           f"({target * bits / 8 / 1024:.1f} kB per second) vs 256 kbit/s for 16 kHz/16-bit.")
