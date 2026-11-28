import numpy as np
import plotly.graph_objects as go
import streamlit as st

from speechprep import hearing as H
from speechprep import signals as S
from speechprep.figs.base import audio_source, noise, play, show, spec_fig
from speechprep.figs.hearing import audiogram_fig
from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(17, "Hearing-aid simulator",
          "Pick a hearing loss, hear what it does to speech, then fit a multiband **WDRC** hearing aid and hear the "
          "aided result through the same loss. Then explore the two limits every hearing aid lives with: **delay** "
          "(comb filtering with the direct sound in an open fit) and **feedback** (howling when the loop gain reaches "
          "0 dB).",
          [("Hearing loss", "audiogram preset (thresholds at 250 Hz–8 kHz)."),
           ("Input level", "talker level at the ear: 55 soft, 65 normal, 80 loud (dB SPL)."),
           ("Noise / SNR", "background noise at the given SNR."),
           ("Gain scale", "fraction of the prescribed gain (1 = full prescription)."),
           ("CT / CR / attack / release", "WDRC compression threshold, ratio and level-detector times.")],
          ["Moderate sloping loss at 55 dB: unaided, the consonants vanish; aided they come back.",
           "Set CR = 1 (linear) and compare 55 vs 80 dB input: soft speech audible means loud speech is too loud.",
           "Add babble at 5 dB SNR: the aid makes everything audible — including the noise. That is the SNR loss.",
           "Release 20 ms vs 2000 ms with noise: listen for pumping vs consonants getting lost."])

t1, t2, t3 = st.tabs(["Loss & fitting", "Delay (comb filter)", "Feedback"])
with t1:
    x, _, _ = audio_source("lab-ha", 3.0, 7)
    c1, c2, c3 = st.columns(3)
    preset = c1.selectbox("Hearing loss", list(H.PRESETS), index=2)
    level = c2.select_slider("Input level (dB SPL)", [45, 55, 65, 75, 85], 65)
    nk = c3.selectbox("Noise", ["none"] + S.NOISE_KINDS, index=0)
    snr = st.slider("SNR (dB)", -5, 25, 10, disabled=nk == "none")
    hl = H.PRESETS[preset]
    x = x * 10 ** ((level - H.DB_FS_TO_SPL) / 20) / (S.rms(x) + 1e-12)
    if nk != "none":
        x, _ = S.mix_at_snr(x, noise(nk, len(x), 3), snr)
    c1, c2, c3, c4, c5 = st.columns(5)
    gs = c1.slider("Gain scale", 0.0, 1.5, 1.0, 0.1)
    ct = c2.slider("CT (dB SPL)", 30, 70, 45)
    cr = c3.slider("CR", 1.0, 4.0, 2.0, 0.5)
    ta = c4.select_slider("Attack (ms)", [1, 2, 5, 10, 20], 5)
    tr = c5.select_slider("Release (ms)", [20, 50, 100, 300, 1000, 2000], 100)
    aided = H.hearing_aid(x, hl, ct=ct, cr=cr, tau_a=ta / 1000, tau_r=tr / 1000, gain_scale=gs)
    unaided_imp = H.simulate_loss(x, hl, smear=2)
    aided_imp = H.simulate_loss(aided, hl, smear=2)
    show(audiogram_fig(hl, preset), 260)
    ref = 10 ** ((70 - H.DB_FS_TO_SPL) / 20) / (S.rms(x) + 1e-12)   # listen with normal-hearing comfort gain
    c1, c2, c3 = st.columns(3)
    with c1:
        show(spec_fig(x, fmax=8000, title="what reaches the ear"), 220)
        play(np.clip(x * ref, -1, 1), label="normal hearing")
    with c2:
        show(spec_fig(unaided_imp, fmax=8000, title="impaired, unaided"), 220)
        play(np.clip(unaided_imp * ref, -1, 1), label="impaired, unaided (simulated)")
    with c3:
        show(spec_fig(aided_imp, fmax=8000, title="impaired, aided"), 220)
        play(np.clip(aided_imp * ref, -1, 1), label="impaired, aided (simulated)")
    st.caption(f"Aid output level: {20 * np.log10(S.rms(aided) + 1e-12) + H.DB_FS_TO_SPL:.0f} dB SPL "
               f"(input {level} dB SPL). Players use the same fixed gain so loudness differences are real.")
with t2:
    render("ha_comb")
with t3:
    render("ha_feedback")
    render("ha_directional")
