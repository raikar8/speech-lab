import numpy as np
import plotly.graph_objects as go
import streamlit as st

from speechprep import beyond as B
from speechprep import signals as S
from speechprep.figs.base import audio_source, play, show
from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(22, "Deepfake defence lab",
          "Two defences against synthetic or manipulated speech. **Watermarking**: hide a keyed bit string in the "
          "audio with a spread-spectrum carrier (informed embedding cancels the speech's own interference), attack "
          "it, and see which processing destroys it. **Detection**: score a spoof countermeasure with EER and the "
          "accept/reject trade-off, including attacks from a generator it never saw. A third tab shows how ASR "
          "errors propagate into spoken-language understanding.",
          [("Strength", "watermark level relative to the speech in each segment (dB)."),
           ("Bits", "payload; more bits = shorter segments = less processing gain per bit."),
           ("Attack", "processing applied after embedding (noise, codecs, resampling, filtering, shifts).")],
          ["Find the weakest strength that still survives μ-law and resampling. Can you hear it?",
           "Time-shift attack: why does a 5 ms shift destroy detection? (No synchronisation.) What would fix it?",
           "Detection tab: turn on the unseen generator. How much does the EER change?"])

t1, t2, t3 = st.tabs(["Watermark", "Spoof detection", "SLU error propagation"])
with t1:
    x, _, _ = audio_source("lab-wm", 4.0, 2)
    c1, c2, c3, c4 = st.columns(4)
    strength = c1.slider("Strength (dB re. speech)", -40, -10, -25)
    nbits = c2.select_slider("Bits", [8, 16, 32, 64], 32)
    att = c3.selectbox("Attack", B.ATTACKS)
    informed = c4.toggle("Informed embedding", True)
    key = st.number_input("Secret key", 0, 10_000, 7)
    bits = np.random.default_rng(int(key) + 1).integers(0, 2, nbits)
    y = B.wm_embed(x, bits, key=int(key), strength_db=strength, informed=informed)
    z = B.attack(y, att)
    got, sc = B.wm_detect(z, nbits, key=int(key))
    _, sc_wrong = B.wm_detect(z, nbits, key=int(key) + 99)
    _, sc_clean = B.wm_detect(B.attack(x, att), nbits, key=int(key))
    c1, c2, c3 = st.columns(3)
    c1.metric("bit accuracy", f"{100 * (got == bits).mean():.0f} %")
    c2.metric("watermark-to-speech ratio", f"{-S.snr_db(x, y):.1f} dB")
    c3.metric("mean |score| (wrong key / unmarked)", f"{np.abs(sc_wrong).mean():.3f} / {np.abs(sc_clean).mean():.3f}",
              help="Detection statistic without the right key or without a watermark: should be near 0.")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=sc * (2 * bits - 1), name="score × true sign (positive = bit correct)"))
    fig.update_xaxes(title="bit index")
    show(fig, 240)
    c1, c2 = st.columns(2)
    play(x, label="original", where=c1)
    play(z, label=f"watermarked + {att}", where=c2)
    st.caption("A teaching watermark: no synchronisation, no error-correcting code, no psychoacoustic model. "
               "Production schemes (and neural ones like AudioSeal) add all three.")
with t2:
    render("spoof_det")
with t3:
    render("slu_cascade")
