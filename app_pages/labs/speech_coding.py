import numpy as np
import streamlit as st

from speechprep import coding as C
from speechprep import evaluation as E
from speechprep import signals as S
from speechprep.figs.base import audio_source, play, show, spec_fig
from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(19, "Build a toy codec",
          "Run the same speech through five coders of increasing sophistication and compare bitrate, measured "
          "quality and what you hear: **μ-law PCM** (64 kbit/s), **ADPCM** (adaptive step, 2–5 bits/sample), an "
          "**LPC vocoder** (~2.4–4 kbit/s, buzzy), a toy **ACELP** with perceptual weighting (~8–14 kbit/s) and an "
          "**MDCT** transform coder. Then drop packets and compare concealment methods.",
          [("Coder", "the algorithm to apply."),
           ("Bits / pulses / step", "the main bitrate knob of each coder."),
           ("LSF bits", "LPC vocoder: bits per line spectral frequency (spectral-envelope precision)."),
           ("Packet loss", "loss rate, burstiness and the concealment method.")],
          ["ADPCM at 2 bits vs 4 bits: where does the noise appear (loud or quiet parts)?",
           "LPC vocoder with 3 vs 6 LSF bits: what happens to vowel quality?",
           "Toy CELP with weighting off vs on: SNR barely changes — does it sound different?",
           "Packet loss 15 % in bursts of 3: zero-fill vs pitch repetition."])

t1, t2, t3 = st.tabs(["Coders", "Packet loss", "Landscape & delay"])
with t1:
    x, _, src = audio_source("lab-codec", 3.0, 12)
    x = E.normalize_active_level(x, -20)
    coder = st.radio("Coder", ["μ-law PCM", "ADPCM", "LPC vocoder", "toy ACELP", "MDCT transform"], horizontal=True)
    if coder == "μ-law PCM":
        bits = st.slider("bits per sample", 4, 10, 8)
        y = C.mulaw_decode(C.mulaw_encode(x, bits=bits), bits=bits)
        kbps = bits * 16
    elif coder == "ADPCM":
        bits = st.slider("bits per sample", 2, 5, 4)
        _, y = C.adpcm_codec(x, bits=bits)
        kbps = bits * 16
    elif coder == "LPC vocoder":
        lb = st.slider("LSF bits (each of 10)", 3, 8, 6)
        y, bps = C.lpc_vocoder(x, lsf_bits=lb)
        kbps = bps / 1000
    elif coder == "toy ACELP":
        c1, c2 = st.columns(2)
        npl = c1.select_slider("pulses per 5 ms subframe", [1, 2, 4, 8], 4)
        wt = c2.toggle("perceptual weighting", True)
        with st.spinner("Searching codebooks…"):
            y, kbps = C.celp_codec(x, n_pulses=npl, weighted=wt)
    else:
        c1, c2 = st.columns(2)
        step = c1.select_slider("quantiser step", [0.002, 0.005, 0.01, 0.02, 0.05], 0.01)
        keep = c2.select_slider("bandwidth (kHz)", [3.4, 5.6, 7.0, 8.0], 7.0)
        y = C.mdct_codec(x, 160, step=step, keep=int(keep * 20))
        kbps = None
    c1, c2 = st.columns(2)
    with c1:
        show(spec_fig(x, fmax=8000, title="original"), 230)
        play(x, label="original")
    with c2:
        show(spec_fig(y, fmax=8000, title=coder), 230)
        play(y, label=coder)
    q = E.quality_report(x, y)
    cols = st.columns(len(q) + 1)
    cols[0].metric("bitrate", f"{kbps:.1f} kbit/s" if kbps else "n/a (entropy coding not modelled)")
    for col, (k, v) in zip(cols[1:], q.items()):
        col.metric(k, f"{v:.2f}")
    st.caption("Waveform metrics (SNR-like) punish the vocoder's and CELP's phase changes even where they sound "
               "fine — another reason codecs are judged by listening tests (week 18).")
with t2:
    render("codec_plc")
with t3:
    render("codec_landscape")
    render("codec_delay")
