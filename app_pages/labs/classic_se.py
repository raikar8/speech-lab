import numpy as np
import streamlit as st

from speechprep import dsp
from speechprep import signals as S
from speechprep.figs.base import audio_source, noise, play, show, spec_fig
from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(11, "Classical noise reduction",
          "Per STFT bin, estimate the noise power, the a-posteriori SNR γ = |Y|²/λ and a smoothed a-priori SNR ξ "
          "(decision-directed), then apply a gain: **spectral subtraction** √(1 − α/γ), **Wiener** ξ/(1+ξ), or "
          "**MMSE-STSA** (Ephraim–Malah). The noise estimate here comes from the first ~0.25 s, which must be "
          "speech-free.",
          [("Noise / SNR", "condition to clean."),
           ("Method", "the gain rule."),
           ("Over-subtraction α / floor", "subtraction only: how much noise to remove, and the minimum gain."),
           ("Smoothing α_dd", "decision-directed smoothing (0.98 typical) — lower values bring musical noise back."),
           ("Gain floor", "Wiener/MMSE minimum gain; deeper floors remove more noise but distort speech.")],
          ["White noise 5 dB, subtraction α=1, floor 0: hear the musical noise. Then try Wiener.",
           "Set α_dd = 0.5 in Wiener: musical noise returns — the smoothing is what removed it.",
           "Babble noise: classical methods barely help. Why? (the noise estimate is from the first 0.25 s).",
           "Record your own voice in a noisy room (leave the first second silent) and clean it."])

x, mask, src = audio_source("lab-cse", 4.0, 5)
x = np.r_[np.zeros(4000), x]
c1, c2 = st.columns(2)
kind = c1.selectbox("Noise", S.NOISE_KINDS, index=1)
snr = c2.slider("SNR (dB)", -5, 25, 5)
y, _ = S.mix_at_snr(x, noise(kind, len(x), 2), snr)
method = st.radio("Method", ["subtraction", "wiener", "mmse"], horizontal=True, index=1)
c1, c2, c3, c4 = st.columns(4)
over = c1.slider("Over-subtraction α", 0.5, 5.0, 2.0, disabled=method != "subtraction")
floor = c2.slider("Spectral floor", 0.0, 0.3, 0.02, disabled=method != "subtraction")
add = c3.slider("Smoothing α_dd", 0.5, 0.995, 0.98, disabled=method == "subtraction")
gmin = c4.slider("Gain floor (dB)", -40, 0, -20, disabled=method == "subtraction")
e = dsp.enhance(y, method, noise_frames=25, over=over, floor=max(floor, 1e-4), alpha=add, g_min=10 ** (gmin / 20))
c1, c2 = st.columns(2)
with c1:
    show(spec_fig(y, fmax=8000, title="noisy"), 260)
    play(y, label="noisy")
with c2:
    show(spec_fig(e, fmax=8000, title=f"enhanced ({method})"), 260)
    play(e, label="enhanced")
if src == "synthetic":
    c1, c2, c3 = st.columns(3)
    c1.metric("SI-SDR", f"{S.si_sdr(x, e):.1f} dB", f"{S.si_sdr(x, e) - S.si_sdr(x, y):+.1f} dB")
    c2.metric("Segmental SNR", f"{S.seg_snr(x, e):.1f} dB", f"{S.seg_snr(x, e) - S.seg_snr(x, y):+.1f} dB")
    c3.metric("Input SI-SDR", f"{S.si_sdr(x, y):.1f} dB")
with st.expander("The gain curves"):
    render("w11_gains")
