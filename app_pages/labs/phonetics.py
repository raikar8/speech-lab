import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from speechprep import phon
from speechprep import signals as S
from speechprep.figs.base import play, show, spec_fig
from speechprep.figures import render
from speechprep.ui import lab_intro

FS = S.SR
ONSETS = ["(none)"] + list(S.PLOSIVES) + list(S.NASALS) + S.FRICATIVES

lab_intro(5, "Spectrogram-reading gym",
          "Speech sounds leave visible signatures: stops have a silent **closure**, a short **burst** and a **voice-onset "
          "time** before voicing; fricatives are long **noise** (high for /s/, lower for /ʃ/); nasals have a low "
          "**murmur** with little energy above 500 Hz; and vowel **formants bend** in from each consonant. Build "
          "syllables with known cues, test yourself on mystery syllables, then look at your own voice.",
          [("Onset / vowel / coda", "the syllable to synthesise (C)V(N)."),
           ("VOT", "override the voice-onset time of a stop (burst + aspiration before voicing)."),
           ("Pitch start / end", "f0 at the start and end of the vowel — a falling or rising contour."),
           ("Wideband / narrowband", "5 ms window (formants, bursts, glottal pulses) vs 40 ms (harmonics, pitch).")],
          ["Make /ba/, /da/, /ga/ with the same vowel. Where does F2 start in each? (labial low, alveolar ~1.8 kHz, "
           "velar high before front vowels.)",
           "Set /t/ and slide VOT from 10 to 80 ms. Where does it stop sounding like /d/?",
           "Compare /s/ and /sh/ centroids. Then imagine an 8 kHz phone line (everything above 4 kHz gone).",
           "Quiz tab: get 8/10 right before moving on.",
           "Your voice tab: say 'You're coming.' and 'You're coming?' and compare the f0 contours."])

tab1, tab2, tab3 = st.tabs(["Build a syllable", "Quiz", "Your voice"])

with tab1:
    c1, c2, c3 = st.columns(3)
    onset = c1.selectbox("Onset", ONSETS, index=ONSETS.index("t"))
    vowel = c2.selectbox("Vowel", list(S.VOWELS), index=4)
    coda = c3.selectbox("Coda", ["(none)", "m", "n"])
    c1, c2, c3, c4 = st.columns(4)
    is_stop = onset in S.PLOSIVES
    vot = c1.slider("VOT (ms)", 5, 100, 15 if onset in "bdg" else 65, disabled=not is_stop)
    f0a = c2.slider("Pitch start (Hz)", 80, 300, 130)
    f0b = c3.slider("Pitch end (Hz)", 80, 300, 110)
    wide = c4.toggle("Wideband", True)
    seed = st.number_input("Variation seed", 0, 99, 3)
    y, labs = S.synth_syllable(None if onset == "(none)" else onset, vowel, f0a, f0b, seed=int(seed),
                               coda=None if coda == "(none)" else coda, vot=vot / 1000 if is_stop else None)
    pad = int(0.1 * FS)
    y = np.r_[np.zeros(pad), y, np.zeros(pad)]
    nfft, hop = (80, 16) if wide else (640, 80)
    fig = spec_fig(y, n_fft=nfft, hop=hop, fmax=8000, title="spectrogram with segment boundaries")
    pos = pad
    for kind, label, n in labs:
        fig.add_vline(x=pos / FS, line=dict(color="white", dash="dot"))
        fig.add_annotation(x=(pos + n / 2) / FS, y=7600, text=f"{kind} {label.split()[0]}", showarrow=False,
                           font=dict(color="white"))
        pos += n
    show(fig, 320)
    t = np.arange(len(y)) / FS
    figw = go.Figure(go.Scatter(x=t[::4], y=y[::4], line=dict(width=1)))
    show(figw, 160, xaxis_title="time (s)")
    play(y, label="syllable")
    rows = [{"segment": f"{k} {lab}", "duration (ms)": round(n / FS * 1000)} for k, lab, n in labs]
    if onset in S.FRICATIVES:
        rows[0]["spectral centroid (Hz)"] = round(phon.spectral_centroid(y[pad:pad + labs[0][2]]))
    st.dataframe(rows, hide_index=True)

with tab2:
    render("phon_quiz")
    with st.expander("Reading routine (from the theory page)"):
        st.markdown("1. silences and energy → 2. voiced vs voiceless → 3. vowels (count syllables) → 4. manner of each "
                    "consonant → 5. F2 transitions for place → 6. VOT/aspiration for voicing → 7. vowel F1/F2 → "
                    "8. prosody.")

with tab3:
    rec = st.audio_input("Record a word or a short sentence")
    if rec is None:
        st.info("Record something — showing a synthetic utterance until then.")
        x, _, _ = S.synth_utterance(2.5, seed=5)
    else:
        x, _ = S.read_wav(rec.getvalue())
        x = x / (np.abs(x).max() + 1e-9) * 0.9
    c1, c2 = st.columns(2)
    with c1:
        show(spec_fig(x, n_fft=80, hop=16, fmax=8000, title="wideband (5 ms)"), 260)
    with c2:
        show(spec_fig(x, n_fft=640, hop=80, fmax=4000, title="narrowband (40 ms)"), 260)
    times, f0 = phon.f0_track(x)
    if np.isfinite(f0).sum() > 3:
        st_ = phon.semitones(f0)
        fig = make_subplots(1, 2, subplot_titles=("f0 (Hz)", "semitones re. median"))
        fig.add_trace(go.Scatter(x=times, y=f0, mode="markers", marker=dict(size=4), name="f0"), 1, 1)
        fig.add_trace(go.Scatter(x=times, y=st_, mode="markers", marker=dict(size=4), name="st"), 1, 2)
        show(fig, 240)
        st.caption(f"Median f0 {np.nanmedian(f0):.0f} Hz; range {np.nanmin(st_):.1f} to {np.nanmax(st_):.1f} semitones. "
                   "Simple autocorrelation tracker — octave jumps are its classic failure.")
    else:
        st.warning("No voiced frames found.")
    play(x)
