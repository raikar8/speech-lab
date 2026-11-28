import numpy as np
import plotly.graph_objects as go
import streamlit as st

from speechprep import signals as S
from speechprep.figs.base import audio_source, heat, play, show, spec_fig, wave_fig
from speechprep.ui import lab_intro

lab_intro(2, "Spectrogram explorer",
          "A spectrogram is a stack of short FFTs: cut the signal into **frames**, multiply each by a **window**, FFT, "
          "and plot magnitude in dB over time. Frame length trades **time resolution** against **frequency "
          "resolution**. Mel filterbanks compress the 257 linear bins into perceptually spaced bands; MFCCs are the "
          "DCT of log-mel energies.",
          [("Window length", "samples per frame (at 16 kHz: 256 = 16 ms, 512 = 32 ms, 1024 = 64 ms)."),
           ("Hop", "samples between frames (160 = 10 ms is standard)."),
           ("Window type", "rect (no taper — leaky), Hann (default), Hamming, Blackman (lowest sidelobes)."),
           ("View", "linear STFT dB, log-mel (what neural models eat) or MFCC (GMM-era features)."),
           ("Dynamic range", "how many dB below the peak are shown; 80 dB shows background noise, 40 dB hides it.")],
          ["Record yourself saying 'sssss…aaaa' — find the fricative noise and the harmonic stack.",
           "Set the window to 1024 on a vowel: individual harmonics appear (narrow-band). Set 128: formant bands appear.",
           "Switch to the rect window and compare the leakage around harmonics.",
           "Compare log-mel with 40 vs 128 bands."])

x, mask, src = audio_source("lab-spec", 3.0, 2)
c1, c2, c3, c4 = st.columns(4)
n_fft = c1.select_slider("Window length", [128, 256, 400, 512, 1024, 2048], 512)
hop = c2.select_slider("Hop", [40, 80, 160, 320], 160)
win = c3.selectbox("Window", ["hann", "hamming", "blackman", "rect"])
rng_db = c4.slider("Dynamic range (dB)", 30, 120, 80)
view = st.radio("View", ["Linear STFT", "Log-mel", "MFCC"], horizontal=True)
show(wave_fig(x, mask=mask, title="waveform"), 180)
if view == "Linear STFT":
    show(spec_fig(x, n_fft=n_fft, hop=hop, win=win, floor=-rng_db, fmax=8000,
                  title=f"{n_fft / 16:.0f} ms {win} window · {S.SR / n_fft:.1f} Hz bins · {S.SR / hop:.0f} frames/s"), 340)
else:
    n_mels = st.slider("Mel bands", 16, 128, 80)
    P = np.abs(S.stft(x, n_fft, hop, win)) ** 2
    lm = np.log10(P @ S.mel_filterbank(n_mels, n_fft).T + 1e-10)
    lm = np.maximum(lm, lm.max() - rng_db / 10)
    if view == "Log-mel":
        show(heat(lm.T, x=np.arange(len(lm)) * hop / S.SR, title=f"log10 mel energy ({n_mels} bands)", xt="s",
                  yt="mel band"), 320)
    else:
        mf = lm @ S.dct_matrix(13, n_mels).T
        show(heat(mf.T[1:], x=np.arange(len(mf)) * hop / S.SR, title="MFCC 1–12", xt="s", yt="coefficient",
                  colorscale="RdBu"), 280)
play(x, label=src)
