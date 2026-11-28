"""Figures (filled in below)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .. import signals as S
from .base import heat, k, noise, play, show, spec_fig, utterance, viz, wave_fig  # noqa: F401

import pandas as pd

from .. import dsp


@viz("w20_griffin")
def w20_griffin():
    st.markdown("**Griffin–Lim: inventing a phase for a magnitude spectrogram.** Start from random phase, then "
                "alternate between 'be a valid STFT' and 'have the right magnitude'.")
    it = st.slider("Iterations", 0, 64, 16, key=k("w15g-i"))
    x, _, _ = utterance(2.0, 61)
    X = S.stft(x)
    y = dsp.griffin_lim(np.abs(X), it, length=len(x))
    Yr = S.stft(y)[:len(X)]
    sc = np.linalg.norm(np.abs(Yr) - np.abs(X)) / np.linalg.norm(np.abs(X))
    c1, c2 = st.columns(2)
    play(x, label="original", where=c1)
    play(y, label=f"Griffin–Lim, {it} iterations · spectral convergence {sc:.2f}", where=c2)
    st.caption("Few iterations sound phasey and reverberant; even many leave a metallic quality — the reason neural "
               "vocoders (WaveNet, WaveRNN, HiFi-GAN) replaced Griffin–Lim after Tacotron 1.")


@viz("w20_mulaw")
def w20_mulaw():
    mu = 255
    x = np.linspace(-1, 1, 400)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    c1, c2 = st.columns(2)
    with c1:
        show(go.Figure(go.Scatter(x=x, y=y)), 260, xaxis_title="input amplitude", yaxis_title="companded",
             title="μ-law (μ = 255)")
    s, _, _ = utterance(2.0, 62)
    s = 0.3 * s
    lin = np.round(s * 127) / 127
    cq = np.round(np.sign(s) * np.log1p(mu * np.abs(s)) / np.log1p(mu) * 127) / 127
    dec = np.sign(cq) * ((1 + mu) ** np.abs(cq) - 1) / mu
    with c2:
        st.metric("8-bit linear SNR", f"{S.snr_db(s, lin):.1f} dB")
        st.metric("8-bit μ-law SNR", f"{S.snr_db(s, dec):.1f} dB")
    st.caption("Fine steps near zero, coarse steps for loud samples — matched to speech's amplitude distribution. "
               "WaveNet predicted one of 256 μ-law levels per sample with a softmax.")


@viz("w20_length_regulator")
def w20_length_regulator():
    st.markdown("**FastSpeech's length regulator**: predict a duration for each phoneme, then repeat its hidden vector "
                "that many frames.")
    speed = st.slider("Speaking-rate control α (durations × 1/α)", 0.5, 2.0, 1.0, key=k("w15l-a"))
    ph = ["h", "ə", "l", "oʊ", "w", "ɜ", "l", "d"]
    dur = np.array([4, 6, 5, 12, 4, 10, 5, 7])
    d2 = np.maximum(1, np.round(dur / speed)).astype(int)
    rng = np.random.default_rng(0)
    H = rng.normal(0, 1, (len(ph), 12))
    E = np.repeat(H, d2, axis=0)
    show(heat(E.T, title=f"{len(ph)} phoneme vectors → {len(E)} frames ({len(E) * 12.5:.0f} ms at 12.5 ms hop)",
              xt="output frame", yt="hidden dim"), 240)
    st.caption("Non-autoregressive: all frames are generated in parallel, so synthesis speed no longer scales with "
               "utterance length, and the model can't skip or repeat words (attention failures of Tacotron).")


@viz("w20_mas")
def w20_mas():
    st.markdown("**Monotonic alignment search** (Glow-TTS/VITS): the best monotonic path through a text × frame "
                "log-likelihood matrix, found by dynamic programming.")
    noise_lvl = st.slider("How noisy the likelihoods are", 0.0, 3.0, 1.0, key=k("w15m-n"))
    rng = np.random.default_rng(2)
    n_tok, n_fr = 8, 40
    true = np.sort(rng.choice(np.arange(1, n_fr), n_tok - 1, replace=False))
    lab = np.searchsorted(true, np.arange(n_fr), side="right")
    L = -2.0 * (np.arange(n_tok)[:, None] != lab[None]) + rng.normal(0, noise_lvl, (n_tok, n_fr))
    Q = np.full((n_tok, n_fr), -np.inf)
    Q[0, 0] = L[0, 0]
    for j in range(1, n_fr):
        for i in range(min(j + 1, n_tok)):
            Q[i, j] = L[i, j] + max(Q[i, j - 1], Q[i - 1, j - 1] if i > 0 else -np.inf)
    path, i = [], n_tok - 1
    for j in range(n_fr - 1, -1, -1):
        path.append(i)
        if i > 0 and j > 0 and Q[i - 1, j - 1] >= Q[i, j - 1]:
            i -= 1
    path = path[::-1]
    fig = heat(L, xt="mel frame", yt="text token", title="log-likelihood of frame j under token i")
    fig.add_scatter(x=np.arange(n_fr), y=path, mode="lines", line=dict(color="white", width=3), name="MAS path")
    show(fig, 280)
    st.caption(f"Recovered durations: {np.bincount(path, minlength=n_tok).tolist()} · true: "
               f"{np.bincount(lab, minlength=n_tok).tolist()}. MAS gives the duration targets that train the duration "
               "predictor — no external aligner needed.")


@viz("w21_rvq")
def w21_rvq():
    st.markdown("**Residual vector quantisation.** Quantise, subtract, quantise the remainder, repeat.")
    c1, c2 = st.columns(2)
    nq = c1.slider("Codebooks used", 1, 6, 3, key=k("w16r-q"))
    kk = c2.select_slider("Codebook size K", [4, 8, 16, 32, 64], 16, key=k("w16r-k"))
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal([-2, 0], 0.7, (300, 2)), rng.normal([2, 1], 0.5, (300, 2)), rng.normal([0, -2], 0.9, (300, 2))]
    books = dsp.rvq_train(X, 6, kk)
    errs = [np.mean(np.sum((X - dsp.rvq_encode_decode(X, books, q)[0]) ** 2, 1)) for q in range(1, 7)]
    Xh, _ = dsp.rvq_encode_decode(X, books, nq)
    fig = go.Figure()
    fig.add_scatter(x=X[:, 0], y=X[:, 1], mode="markers", marker=dict(size=4, opacity=0.4), name="encoder outputs")
    fig.add_scatter(x=Xh[:, 0], y=Xh[:, 1], mode="markers", marker=dict(size=6, symbol="x"), name=f"reconstruction ({nq} stages)")
    c1, c2 = st.columns([3, 2])
    with c1:
        show(fig, 300)
    with c2:
        show(go.Figure(go.Bar(x=list(range(1, 7)), y=errs)), 300, xaxis_title="codebooks", yaxis_title="MSE",
             title="error per added stage")
    st.caption(f"{nq} × log2({kk}) = {nq * np.log2(kk):.0f} bits per vector. Each stage refines the previous one, so "
               "a codec can drop the last stages to lower its bitrate (bitrate scalability), and the first codebook "
               "carries the coarsest — most 'semantic' — information.")


@viz("w21_codecs")
def w21_codecs():
    rows = [
        ["Opus (SILK/CELT)", 2012, "48 kHz", "–", "–", "6–510 kbps", "DSP codec (LPC + MDCT), not tokens"],
        ["HuBERT k-means units", 2021, "16 kHz", "50", "1 × K=100–2000", "~0.3–0.55 kbps", "semantic only; can't rebuild the voice"],
        ["SoundStream", 2021, "24 kHz", "75", "up to 12–24 RVQ × 1024", "3–18 kbps", "first neural RVQ codec"],
        ["EnCodec", 2022, "24 kHz", "75", "2–32 RVQ × 1024", "1.5–24 kbps", "VALL-E / MusicGen tokens"],
        ["DAC", 2023, "44.1 kHz", "86", "9 RVQ × 1024", "~8 kbps", "high fidelity, factorised codes"],
        ["SpeechTokenizer", 2023, "16 kHz", "50", "8 RVQ × 1024", "4 kbps", "layer 1 distilled from HuBERT"],
        ["Mimi (Kyutai)", 2024, "24 kHz", "12.5", "8 RVQ × 2048", "1.1 kbps", "streaming; semantic first codebook; Moshi"],
        ["WavTokenizer", 2024, "24 kHz", "40 / 75", "1 × 4096", "0.5–0.9 kbps", "single codebook"],
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Codec / tokens", "Year", "Audio", "Frames/s", "Codebooks",
                                             "Bitrate", "Notes"]), hide_index=True, width="stretch")
    st.caption("Bitrate = frames/s × codebooks × log2(K). The trend is fewer tokens per second (12.5 Hz) with "
               "semantic information pushed into the first codebook — exactly what audio LLMs need.")
    c1, c2, c3 = st.columns(3)
    fr = c1.number_input("Frames per second", 1.0, 200.0, 12.5, key=k("w16c-f"))
    nq = c2.number_input("Codebooks", 1, 32, 8, key=k("w16c-q"))
    kk = c3.number_input("Codebook size", 2, 65536, 2048, key=k("w16c-k"))
    st.metric("Bitrate", f"{fr * nq * np.log2(kk) / 1000:.2f} kbps",
              f"{fr * nq:.0f} tokens/s if every codebook is a separate token", delta_color="off")
