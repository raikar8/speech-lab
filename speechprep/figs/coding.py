"""Week 19 figures: codec landscape, toy CELP, MDCT/TDAC, packet-loss concealment, mouth-to-ear delay."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import plotly.graph_objects as go
import scipy.signal as sps
import streamlit as st
from plotly.subplots import make_subplots

from .. import coding as C
from .. import signals as S
from .base import play, show, spec_fig, utterance, viz

# Published parameters only (no quality scores): name, year, min kbit/s, max kbit/s, bandwidth, frame ms, family
CODECS = [
    ("G.711 (μ/A-law)", 1972, 64, 64, "NB", 0.125, "waveform"),
    ("G.726 ADPCM", 1990, 16, 40, "NB", 0.125, "waveform"),
    ("G.722 SB-ADPCM", 1988, 48, 64, "WB", 0.125, "waveform"),
    ("LPC-10 (FS1015)", 1984, 2.4, 2.4, "NB", 22.5, "parametric"),
    ("G.729 CS-ACELP", 1996, 8, 8, "NB", 10, "CELP"),
    ("AMR-NB", 1999, 4.75, 12.2, "NB", 20, "CELP"),
    ("AMR-WB / G.722.2", 2001, 6.6, 23.85, "WB", 20, "CELP"),
    ("Opus", 2012, 6, 510, "NB–FB", 20, "hybrid LP + MDCT"),
    ("EVS", 2014, 5.9, 128, "NB–FB", 20, "switched ACELP/MDCT"),
    ("LC3 (LE Audio)", 2020, 16, 320, "NB–FB", 10, "MDCT"),
    ("Lyra (v1)", 2021, 3, 3, "WB", 40, "neural"),
    ("EnCodec (24 kHz)", 2022, 1.5, 24, "FB", 13.3, "neural RVQ"),
]
BAND_HZ = {"NB": 3400, "WB": 7000, "NB–FB": 20000, "FB": 12000}


@viz("codec_landscape")
def codec_landscape():
    st.caption("Codecs by year and bitrate range (log scale). Colour = family. Published operating ranges only — "
               "quality depends on mode, content and conditions, so no 'MOS' is plotted.")
    fams = sorted({c[6] for c in CODECS})
    fig = go.Figure()
    for fam in fams:
        rows = [c for c in CODECS if c[6] == fam]
        for name, yr, lo, hi, band, fr, _ in rows:
            fig.add_trace(go.Scatter(x=[yr, yr], y=[lo, hi], mode="lines+markers", name=fam, legendgroup=fam,
                                     showlegend=name == rows[0][0], line=dict(width=6),
                                     hovertext=f"{name}: {lo}–{hi} kbit/s, {band}, {fr} ms frames"))
            fig.add_annotation(x=yr, y=np.log10(hi), text=name, showarrow=False, yshift=12, font=dict(size=9))
    fig.update_yaxes(type="log", title="bitrate (kbit/s)")
    fig.update_xaxes(title="year standardised / released")
    show(fig, 380)
    st.dataframe([{"codec": n, "year": y, "kbit/s": f"{lo}–{hi}" if lo != hi else f"{lo}", "bandwidth": b,
                   "frame (ms)": fr, "family": f} for n, y, lo, hi, b, fr, f in CODECS], hide_index=True,
                 width="stretch")


@lru_cache(maxsize=8)
def _celp(n_pulses, weighted):
    x, _, _ = utterance(2.0, 4)
    y, kb = C.celp_codec(x, n_pulses=n_pulses, weighted=weighted)
    return x, y, kb


@viz("codec_celp")
def codec_celp():
    st.caption("A toy ACELP codec (10th-order LPC, 20 ms frames, 5 ms subframes, pitch lag + signed pulses). "
               "Perceptual weighting shapes the coding noise to follow the speech spectrum.")
    c1, c2 = st.columns(2)
    npl = c1.select_slider("pulses per subframe", [1, 2, 4, 8], 4, key="ce-n")
    wt = c2.toggle("perceptual weighting W(z)", True, key="ce-w")
    x, y, kb = _celp(npl, wt)
    noise = y - x
    f, Px = sps.welch(x, 16000, nperseg=512)
    _, Pn = sps.welch(noise, 16000, nperseg=512)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f, y=10 * np.log10(Px + 1e-12), name="speech spectrum"))
    fig.add_trace(go.Scatter(x=f, y=10 * np.log10(Pn + 1e-12), name="coding noise spectrum"))
    fig.update_xaxes(title="Hz")
    fig.update_yaxes(title="dB")
    show(fig, 280)
    c1, c2, c3 = st.columns(3)
    c1.metric("bitrate (approx.)", f"{kb:.1f} kbit/s")
    c2.metric("SNR", f"{S.snr_db(x, y):.1f} dB")
    c3.metric("segmental SNR", f"{S.seg_snr(x, y):.1f} dB")
    c1, c2 = st.columns(2)
    play(x, label="original", where=c1)
    play(y, label="toy CELP", where=c2)


@viz("codec_mdct")
def codec_mdct():
    st.caption("MDCT with a sine window and 50 % overlap: each block's inverse contains time-domain aliasing (left), "
               "which the neighbouring block cancels in the overlap-add (TDAC). Quantise the coefficients and listen.")
    N = 160
    x, _, _ = utterance(2.0, 8)
    seg = x[8000:8000 + 2 * N]
    w = C.mdct_window(N)
    rec = w * C.imdct(C.mdct(w * seg, N), N)
    fig = make_subplots(1, 2, subplot_titles=("one block: input vs its windowed inverse (aliased)", "Hz"))
    fig.add_trace(go.Scatter(y=w * seg, name="windowed input"), 1, 1)
    fig.add_trace(go.Scatter(y=rec, name="inverse of this block alone"), 1, 1)
    step = st.select_slider("quantiser step (relative)", [0.0, 0.01, 0.03, 0.1, 0.3], 0.03, key="md-s")
    keep = st.select_slider("keep MDCT bins (of 160 = 8 kHz)", [40, 80, 112, 140, 160], 160, key="md-k")
    y = C.mdct_codec(x, N, step=step * np.abs(x).max() * 4, keep=keep)
    f, Px = sps.welch(x, 16000, nperseg=512)
    _, Py = sps.welch(y - x, 16000, nperseg=512)
    fig.add_trace(go.Scatter(x=f, y=10 * np.log10(Px + 1e-12), name="speech"), 1, 2)
    fig.add_trace(go.Scatter(x=f, y=10 * np.log10(Py + 1e-12), name="coding error"), 1, 2)
    show(fig, 300)
    st.caption(f"Reconstruction SNR {S.snr_db(x, y):.1f} dB; bandwidth {keep * 50} Hz.")
    play(y, label="MDCT coded")


@viz("codec_plc")
def codec_plc():
    c1, c2, c3 = st.columns(3)
    rate = c1.slider("packet loss (%)", 0, 30, 10, key="pl-r") / 100
    burst = c2.select_slider("mean burst length (frames)", [1, 2, 3, 5], 1, key="pl-b")
    meth = c3.radio("concealment", ["zero", "repeat-frame", "repeat-pitch"], index=2, key="pl-m")
    x, _, _ = utterance(4.0, 9)
    lost = C.loss_pattern(len(x) // 320 + 1, rate, burst, seed=3)
    y = C.conceal(x, lost, 320, meth)
    fig = spec_fig(y, fmax=8000, title=f"{100 * lost.mean():.0f} % of 20 ms frames lost")
    for i in np.flatnonzero(lost):
        fig.add_vrect(x0=i * 0.02, x1=(i + 1) * 0.02, fillcolor="red", opacity=0.25, line_width=0)
    show(fig, 260)
    play(y, label=f"{meth} concealment")


@viz("codec_delay")
def codec_delay():
    st.caption("One-way mouth-to-ear delay of a mobile/VoIP call, stage by stage. Typical values; change them to "
               "match your system. ITU-T G.114 recommends < ~150 ms for interactive conversation.")
    stages = [("capture buffer + AEC/NS", 10), ("codec frame", 20), ("look-ahead", 6.5), ("encode", 2),
              ("packetise + uplink radio", 20), ("core network / internet", 30), ("downlink radio", 20),
              ("jitter buffer", 40), ("decode + PLC", 2), ("playout buffer + DAC", 10)]
    vals = []
    cols = st.columns(5)
    for i, (n, v) in enumerate(stages):
        vals.append(cols[i % 5].number_input(n, 0.0, 300.0, float(v), 1.0, key=f"dl-{i}"))
    cum = np.cumsum([0] + vals[:-1])
    fig = go.Figure(go.Bar(y=[s[0] for s in stages], x=vals, base=cum, orientation="h"))
    fig.add_vline(x=150, line=dict(color="red", dash="dash"), annotation_text="G.114 ~150 ms")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="ms")
    show(fig, 360)
    st.metric("total one-way delay", f"{sum(vals):.0f} ms")
