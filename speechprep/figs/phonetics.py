"""Week 5 figures: IPA charts, acoustic cues of sound classes, VOT continuum, spectrogram quiz, prosody."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import plotly.graph_objects as go
import scipy.signal as sps
import streamlit as st

from .. import signals as S
from .base import play, show, spec_fig, viz

FS = S.SR

# Consonant chart for English (place columns, manner rows); voiceless before voiced.
PLACES = ["bilabial", "labiodental", "dental", "alveolar", "post-alveolar", "palatal", "velar", "glottal"]
MANNERS = {
    "plosive": ["p b", "", "", "t d", "", "", "k g", "(ʔ)"],
    "nasal": ["m", "", "", "n", "", "", "ŋ", ""],
    "fricative": ["", "f v", "θ ð", "s z", "ʃ ʒ", "", "", "h"],
    "affricate": ["", "", "", "", "tʃ dʒ", "", "", ""],
    "approximant": ["(w)", "", "", "ɹ", "", "j", "w", ""],
    "lateral approx.": ["", "", "", "l", "", "", "", ""],
}
EXAMPLES = {"p": "pin", "b": "bin", "t": "tin", "d": "din", "k": "kin", "g": "go", "m": "me", "n": "no", "ŋ": "sing",
            "f": "fan", "v": "van", "θ": "thin", "ð": "this", "s": "sip", "z": "zip", "ʃ": "ship", "ʒ": "vision",
            "h": "hat", "tʃ": "chin", "dʒ": "gin", "ɹ": "red", "j": "yes", "w": "we", "l": "let", "ʔ": "uh-oh"}


@viz("phon_ipa")
def phon_ipa():
    st.caption("English consonants by place (columns) and manner (rows). In each cell the voiceless sound comes first.")
    rows = []
    for manner, cells in MANNERS.items():
        rows.append({"manner": manner, **{p: c for p, c in zip(PLACES, cells)}})
    st.dataframe(rows, hide_index=True, width="stretch")
    sym = st.selectbox("Example word for a symbol", list(EXAMPLES), key="ipa-sym")
    st.write(f"/{sym}/ as in **{EXAMPLES[sym]}**")
    st.caption("Vowels: the F1–F2 plane is the acoustic version of the IPA vowel chart (high vowels top, front left). "
               "Click a vowel to hear it synthesised.")
    fig = go.Figure()
    names = list(S.VOWELS)
    F1 = [S.VOWELS[v][0] for v in names]
    F2 = [S.VOWELS[v][1] for v in names]
    fig.add_trace(go.Scatter(x=F2, y=F1, mode="markers+text", text=names, textposition="top center",
                             marker=dict(size=10)))
    fig.update_xaxes(title="F2 (Hz) — front ←", autorange="reversed")
    fig.update_yaxes(title="F1 (Hz) — close ↑", autorange="reversed")
    show(fig, 360)
    v = st.selectbox("Hear a vowel", names, key="ipa-v")
    play(0.8 * S.vowel(v, 120, 0.5), label=v)


@lru_cache(maxsize=64)
def _syl(onset, vowel, seed=1, vot=None, f0a=125.0, f0b=110.0):
    y, labs = S.synth_syllable(onset if onset != "-" else None, vowel, f0a, f0b, seed=seed, vot=vot)
    pad = np.zeros(int(0.12 * FS))
    return np.r_[pad, y, pad], labs


@viz("phon_classes")
def phon_classes():
    st.caption("The same vowel after different consonants. Look for: the silent closure and burst of stops, the long "
               "noise of fricatives (high for /s/, lower for /ʃ/), the low murmur of nasals, and how the vowel's "
               "formants bend in from the consonant (the transitions).")
    c1, c2, c3 = st.columns(3)
    group = c1.radio("Compare", ["stops: b d g", "stops: p t k", "fricatives: s sh f h", "nasals: m n"], key="pc-g")
    vowel = c2.selectbox("Vowel", list(S.VOWELS), index=3, key="pc-v")
    wide = c3.toggle("Wideband (5 ms window)", True, key="pc-w")
    onsets = {"stops: b d g": ["b", "d", "g"], "stops: p t k": ["p", "t", "k"],
              "fricatives: s sh f h": ["s", "sh", "f", "h"], "nasals: m n": ["m", "n"]}[group]
    cols = st.columns(len(onsets))
    nfft, hop = (80, 16) if wide else (640, 80)
    for col, o in zip(cols, onsets):
        y, labs = _syl(o, vowel)
        with col:
            fig = spec_fig(y, n_fft=nfft, hop=hop, title=f"/{o}/ + {vowel.split()[0]}", fmax=8000)
            fig.data[0].showscale = False
            show(fig, 260)
            play(y, label=f"/{o}a/")
            parts = ", ".join(f"{k} {n / FS * 1000:.0f} ms" for k, _, n in labs)
            st.caption(parts)


@viz("phon_vot")
def phon_vot():
    st.caption("A /da/–/ta/ continuum: only the voice-onset time changes (burst + aspiration before voicing). Listen "
               "for where /da/ turns into /ta/ — for English listeners usually around 25–35 ms.")
    vot = st.slider("VOT (ms)", 0, 90, 10, 5, key="vot-ms")
    y, labs = _syl("d" if vot < 30 else "t", "ɑ (father)", seed=4, vot=max(vot, 8) / 1000)
    show(spec_fig(y, n_fft=256, hop=32, fmax=8000, title=f"VOT = {vot} ms"), 260)
    play(y, label="syllable")


QUIZ_ITEMS = ["b", "d", "g", "p", "t", "k", "s", "sh", "f", "m", "n"]
CLASS_OF = {"b": "voiced stop", "d": "voiced stop", "g": "voiced stop", "p": "voiceless stop", "t": "voiceless stop",
            "k": "voiceless stop", "s": "fricative", "sh": "fricative", "f": "fricative", "m": "nasal", "n": "nasal"}


@viz("phon_quiz")
def phon_quiz():
    st.caption("Spectrogram-reading practice: what kind of consonant starts this syllable? Decide from the picture "
               "first, then listen to check.")
    ss = st.session_state
    if "pq-item" not in ss:
        ss["pq-item"], ss["pq-seed"], ss["pq-score"] = "d", 1, [0, 0]
    o, seed = ss["pq-item"], ss["pq-seed"]
    vowels = list(S.VOWELS)
    y, _ = _syl(o, vowels[seed % len(vowels)], seed=seed)
    show(spec_fig(y, n_fft=256, hop=32, fmax=8000, title="mystery syllable"), 260)
    with st.expander("Listen"):
        play(y)
    ans = st.radio("Onset is a…", ["voiced stop", "voiceless stop", "fricative", "nasal"], horizontal=True,
                   key=f"pq-ans-{seed}")
    c1, c2 = st.columns(2)
    if c1.button("Check", key=f"pq-check-{seed}"):
        ss["pq-score"][1] += 1
        if ans == CLASS_OF[o]:
            ss["pq-score"][0] += 1
            st.success(f"Correct — it was /{o}/ ({CLASS_OF[o]}).")
        else:
            st.error(f"It was /{o}/ — a {CLASS_OF[o]}.")
    if c2.button("Next syllable", key=f"pq-next-{seed}"):
        rng = np.random.default_rng(seed + 17)
        ss["pq-item"] = QUIZ_ITEMS[int(rng.integers(len(QUIZ_ITEMS)))]
        ss["pq-seed"] = seed + 1
        st.rerun()
    st.caption(f"Score this session: {ss['pq-score'][0]} / {ss['pq-score'][1]}")


def _contour_speech(f0_track: np.ndarray, vowel="ɑ (father)", seed=0):
    src = S.rosenberg_source(f0_track, FS, seed=seed)
    F = np.tile(np.array(S.VOWELS[vowel], float), (len(f0_track), 1))
    y = S._tv_formant_filter(src, F, S.BANDWIDTHS, FS)
    y = sps.lfilter([1, -0.95], [1], y)
    return 0.8 * S._env(y, FS, 0.03) / (np.abs(y).max() + 1e-9)


@viz("phon_prosody")
def phon_prosody():
    st.caption("Intonation and tone on one vowel. Narrowband view (40 ms window) so you can see the harmonics follow "
               "the pitch. Mandarin uses four lexical tones; English uses contours over phrases.")
    pat = st.radio("Contour", ["statement (declination + final fall)", "yes/no question (final rise)",
                               "Mandarin tone 1 (high level)", "tone 2 (rising)", "tone 3 (dipping)", "tone 4 (falling)"],
                   key="pr-pat", horizontal=True)
    dur = 0.9 if pat.startswith(("statement", "yes")) else 0.45
    t = np.linspace(0, 1, int(dur * FS))
    base = 130.0
    if pat.startswith("statement"):
        f0 = base * (1.15 - 0.15 * t) * np.where(t > 0.75, 1 - 0.5 * (t - 0.75), 1)
    elif pat.startswith("yes"):
        f0 = base * (1.05 - 0.1 * t) * np.where(t > 0.7, 1 + 1.6 * (t - 0.7), 1)
    elif "1" in pat:
        f0 = np.full_like(t, 1.45 * base)
    elif "2" in pat:
        f0 = base * (1.0 + 0.45 * t ** 1.3)
    elif "3" in pat:
        f0 = base * (1.0 - 0.3 * np.sin(np.pi * np.minimum(t * 1.4, 1)) + 0.25 * np.maximum(t - 0.7, 0) / 0.3)
    else:
        f0 = base * (1.5 - 0.65 * t)
    y = _contour_speech(f0)
    fig = spec_fig(y, n_fft=640, hop=80, fmax=1500, title="narrowband spectrogram (harmonics)")
    fig.add_trace(go.Scatter(x=np.arange(len(f0))[::160] / FS, y=f0[::160], mode="lines", name="f0",
                             line=dict(color="white", width=3)))
    show(fig, 300)
    st.caption(f"f0 range {f0.min():.0f}–{f0.max():.0f} Hz = {12 * np.log2(f0.max() / f0.min()):.1f} semitones")
    play(y)
