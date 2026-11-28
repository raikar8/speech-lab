"""Week 22 figures: SLU error propagation, wait-k latency, arousal cues, spoof-detection DET/EER, per-slice WER."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import plotly.graph_objects as go
import scipy.signal as sps
import streamlit as st
from plotly.subplots import make_subplots

from .. import beyond as B
from .. import evaluation as E
from .. import phon
from .. import signals as S
from .base import play, show, viz


@lru_cache(maxsize=4)
def _slu_curve():
    w = np.arange(0, 0.61, 0.05)
    rows = [B.slu_eval(float(x), 300, 1) for x in w]
    return w, rows


@viz("slu_cascade")
def slu_cascade():
    st.caption("A cascade SLU (keyword intents + regex slots) on 300 synthetic car commands, with ASR errors injected "
               "at increasing WER. Slots (names, numbers) break faster than intents — task success needs both.")
    w, rows = _slu_curve()
    fig = go.Figure()
    for k in rows[0]:
        fig.add_trace(go.Scatter(x=100 * w, y=[100 * r[k] for r in rows], name=k, mode="lines+markers"))
    fig.update_xaxes(title="injected WER (%)")
    fig.update_yaxes(title="%", range=[0, 102])
    show(fig, 300)
    wer = st.slider("show examples at WER (%)", 0, 60, 20, 5, key="slu-w") / 100
    rng = np.random.default_rng(3)
    ex = []
    for t, i, s in B.make_commands(6, 5):
        h = B.inject_errors(t, wer, rng)
        pi, ps = B.keyword_nlu(h)
        ex.append({"spoken": t, "ASR output": h, "intent ✓": pi == i, "predicted intent": pi, "slots": str(ps)})
    st.dataframe(ex, hide_index=True, width="stretch")


@viz("st_waitk")
def st_waitk():
    st.caption("wait-k: read k source words, then alternate write/read. Average Lagging (AL) measures how far the "
               "translator trails an ideal one that translates at a constant rate.")
    c1, c2, c3 = st.columns(3)
    k = c1.slider("k", 1, 8, 3, key="wk-k")
    ns = c2.slider("source words", 4, 20, 12, key="wk-s")
    nt = c3.slider("target words", 4, 20, 12, key="wk-t")
    g = B.wait_k_delays(ns, nt, k)
    al = B.average_lagging(g, ns, nt)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g, y=np.arange(1, nt + 1), mode="lines+markers", line_shape="hv",
                             name="wait-k: source read before each target word"))
    fig.add_trace(go.Scatter(x=(np.arange(nt)) * ns / nt, y=np.arange(1, nt + 1), mode="lines",
                             line=dict(dash="dot"), name="ideal (constant-rate)"))
    fig.update_xaxes(title="source words read", range=[0, ns + 0.5])
    fig.update_yaxes(title="target word index")
    show(fig, 300)
    st.metric("Average Lagging", f"{al:.2f} source words")


def _styled(arousal: float, seed: int = 4):
    """Synthetic 'arousal' manipulation: higher arousal = higher, wider f0, faster rate, louder, flatter spectral tilt."""
    f0 = 110 * (1 + 0.35 * arousal)
    x, _, _ = S.synth_utterance(3.0, seed=seed, f0=f0, pause_range=(0.25 - 0.15 * arousal, 0.5 - 0.3 * arousal))
    # widen pitch range by mixing in a resampled copy is overkill; tilt + level instead
    if arousal > 0:
        x = x + arousal * 0.6 * sps.lfilter([1, -1], [1], x)
    return x / (np.abs(x).max() + 1e-9) * (0.3 + 0.6 * arousal)


@viz("para_arousal")
def para_arousal():
    st.caption("Arousal is carried by pitch, loudness, rate and spectral tilt — easy to measure, easy to confuse with "
               "a loud room or a high-pitched voice. (Synthetic manipulation of one utterance.)")
    a = st.slider("arousal (synthetic)", 0.0, 1.0, 0.2, 0.1, key="ar-a")
    x = _styled(a)
    _, f0 = phon.f0_track(x)
    v = np.isfinite(f0)
    P = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / S.SR)
    tilt = 10 * np.log10(P[f > 1000].sum() / (P[f <= 1000].sum() + 1e-12))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("median f0", f"{np.nanmedian(f0):.0f} Hz" if v.any() else "—")
    c2.metric("level", f"{20 * np.log10(S.rms(x)):.1f} dBFS")
    c3.metric("voiced fraction", f"{100 * v.mean():.0f} %")
    c4.metric("energy >1 kHz vs <1 kHz", f"{tilt:.1f} dB")
    play(x)


@lru_cache(maxsize=8)
def _scores(sep: float, unseen: bool):
    rng = np.random.default_rng(0)
    bona = rng.normal(sep / 2, 1, 2000)
    spoof = rng.normal(-sep / 2, 1, 2000)
    if unseen:      # a new generator the detector never saw: its scores overlap bona fide much more
        spoof = np.r_[spoof[:1000], rng.normal(sep / 2 - 0.5, 1.1, 1000)]
    return bona, spoof


@viz("spoof_det")
def spoof_det():
    st.caption("Countermeasure scores (higher = more likely bona fide). Move the threshold and watch the trade-off; "
               "the EER is where false acceptances of spoofs equal false rejections of real users.")
    c1, c2, c3 = st.columns(3)
    sep = c1.slider("separation of score distributions", 0.5, 5.0, 3.0, 0.25, key="sp-s")
    unseen = c2.toggle("half of the spoofs come from an unseen generator", False, key="sp-u")
    bona, spoof = _scores(sep, unseen)
    e, th_e = B.eer(bona, spoof)
    th = c3.slider("threshold", -5.0, 5.0, float(round(th_e, 1)), 0.1, key="sp-t")
    fig = make_subplots(1, 2, subplot_titles=("score distributions", "DET-style trade-off"))
    fig.add_trace(go.Histogram(x=bona, name="bona fide", opacity=0.6, nbinsx=60), 1, 1)
    fig.add_trace(go.Histogram(x=spoof, name="spoof", opacity=0.6, nbinsx=60), 1, 1)
    fig.add_vline(x=th, line=dict(color="black", dash="dash"), row=1, col=1)
    t, far, frr = B.det_curve(bona, spoof)
    fig.add_trace(go.Scatter(x=100 * far, y=100 * frr, name="FRR vs FAR"), 1, 2)
    fig.add_trace(go.Scatter(x=[100 * e], y=[100 * e], mode="markers", marker=dict(size=10), name="EER"), 1, 2)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(type="log", range=[-1, 2], title="spoofs accepted (%)", row=1, col=2)
    fig.update_yaxes(type="log", range=[-1, 2], title="real users rejected (%)", row=1, col=2)
    show(fig, 320)
    c1, c2, c3 = st.columns(3)
    c1.metric("EER", f"{100 * e:.1f} %")
    c2.metric("spoofs accepted at threshold", f"{100 * (spoof >= th).mean():.1f} %")
    c3.metric("real users rejected", f"{100 * (bona < th).mean():.1f} %")


@viz("fair_slices")
def fair_slices():
    st.caption("Simulated evaluation: per-slice WER with bootstrap 95 % CIs. The average hides the worst slice; small "
               "slices have wide intervals — collect enough data per slice before drawing conclusions.")
    n_small = st.select_slider("utterances in the smallest slice", [30, 100, 300, 1000], 100, key="fs-n")
    rng = np.random.default_rng(5)
    slices = {"accent A (majority)": (0.06, 3000), "accent B": (0.09, 800), "accent C": (0.13, n_small),
              "children": (0.18, n_small), "speech impairment": (0.27, max(n_small // 2, 20)),
              "in-car, 130 km/h": (0.11, 600)}
    rows, tot_e, tot_w = [], 0, 0
    for name, (p, n) in slices.items():
        words = rng.integers(5, 20, n)
        err = rng.binomial(words, np.clip(p * rng.gamma(0.7, 1 / 0.7, n), 0, 1))
        lo, hi = np.percentile(E._bootstrap_ratio(err, words, 1000, 0), [2.5, 97.5])
        rows.append((name, err.sum() / words.sum(), lo, hi, n))
        tot_e += err.sum()
        tot_w += words.sum()
    fig = go.Figure(go.Bar(x=[r[0] for r in rows], y=[100 * r[1] for r in rows],
                           error_y=dict(type="data", symmetric=False, array=[100 * (r[3] - r[1]) for r in rows],
                                        arrayminus=[100 * (r[1] - r[2]) for r in rows])))
    fig.add_hline(y=100 * tot_e / tot_w, line=dict(dash="dash"), annotation_text="pooled average")
    fig.update_yaxes(title="WER (%)")
    show(fig, 320)
    worst = max(rows, key=lambda r: r[1])
    st.caption(f"Pooled WER {100 * tot_e / tot_w:.1f} %; worst slice '{worst[0]}' {100 * worst[1]:.1f} % "
               f"(n = {worst[4]} utterances).")
