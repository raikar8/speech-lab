"""Figures (filled in below)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .. import signals as S
from .base import heat, k, noise, play, show, spec_fig, utterance, viz, wave_fig  # noqa: F401

import pandas as pd
from scipy import signal as sps

from ..embedded import CHIPS, MODELS


@viz("w19_latency_terms")
def w19_latency_terms():
    st.markdown("**Where real-time latency comes from** for one block-based processing stage.")
    c1, c2, c3, c4, c5 = st.columns(5)
    frame = c1.slider("Frame/window (ms)", 1, 64, 20, key=k("w19l-f"))
    hop = c2.slider("Hop (ms)", 1, 32, 10, key=k("w19l-h"))
    la = c3.slider("Look-ahead (ms)", 0, 200, 0, key=k("w19l-la"))
    comp = c4.slider("Compute per hop (ms)", 0.1, 20.0, 2.0, key=k("w19l-c"))
    io = c5.slider("I/O buffers in+out (ms)", 0, 80, 10, key=k("w19l-io"))
    parts = {"frame (algorithmic)": frame, "look-ahead": la, "compute": comp, "I/O buffering": io}
    fig = go.Figure()
    s = 0
    for i, (n, v) in enumerate(parts.items()):
        fig.add_bar(y=["latency"], x=[v], base=[s], orientation="h", name=n, text=[f"{n}: {v:g}"], textposition="inside")
        s += v
    show(fig, 180, barmode="stack", xaxis_title="ms")
    util = comp / hop
    (st.error if util >= 1 else st.warning if util > 0.5 else st.success)(
        f"Total ≈ {s:.1f} ms · processor utilisation for this stage = compute/hop = {util:.0%}"
        + (" — NOT real time: work arrives faster than it can be done." if util >= 1 else
           " — tight: little headroom for jitter and other tasks." if util > 0.5 else " — comfortable."))


@viz("w19_jitter")
def w19_jitter():
    st.markdown("**Deadlines and jitter.** Each 10 ms block must be processed before the next arrives. Average speed "
                "isn't enough — the slowest block decides.")
    c1, c2, c3 = st.columns(3)
    mean = c1.slider("Mean compute per block (ms)", 1.0, 10.0, 6.0, key=k("w19j-m"))
    jit = c2.slider("Jitter (std, ms)", 0.0, 4.0, 1.5, key=k("w19j-j"))
    buf = c3.slider("Output buffer (blocks of slack)", 0, 4, 1, key=k("w19j-b"))
    rng = np.random.default_rng(0)
    n = 500
    ct = np.maximum(0.2, rng.normal(mean, jit, n) + (rng.random(n) < 0.01) * rng.uniform(5, 15, n))
    finish, t, misses = [], 0.0, 0
    for i, c in enumerate(ct):
        t = max(t, i * 10.0) + c
        finish.append(t)
        if t > (i + 1 + buf) * 10.0:
            misses += 1
    lateness = np.array(finish) - (np.arange(n) + 1) * 10.0
    fig = go.Figure(go.Scatter(y=lateness, mode="lines"))
    fig.add_hline(y=buf * 10.0, line_dash="dash", annotation_text="deadline (incl. slack)")
    show(fig, 240, xaxis_title="block", yaxis_title="finish time − block end (ms)")
    st.caption(f"{misses} deadline misses in {n} blocks (= audible glitches/dropouts). p99 compute "
               f"{np.percentile(ct, 99):.1f} ms. Rare spikes (1% here: page faults, GC, thermal throttling, other "
               "threads) matter more than the mean; extra buffering hides them at the cost of latency.")


@viz("w19_chips")
def w19_chips():
    df = pd.DataFrame(CHIPS, columns=["Target", "Example", "Compute (order of)", "RAM", "Typical speech workloads"])
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("Orders of magnitude for planning, not datasheet values — always benchmark the real chip.")


@viz("w19_fit")
def w19_fit():
    st.markdown("**Will it fit?** Pick a model and a target.")
    c1, c2, c3 = st.columns(3)
    m = c1.selectbox("Model", [r[0] for r in MODELS], index=3, key=k("w19f-m"))
    bits = c2.select_slider("Weight precision (bits)", [32, 16, 8, 4], 8, key=k("w19f-b"))
    gmacs = c3.number_input("Target sustained GMAC/s you can use", 0.01, 5000.0, 5.0, key=k("w19f-g"))
    name, params_m, mac_s, kind = next(r for r in MODELS if r[0] == m)
    mem = params_m * 1e6 * bits / 8 / 1e6
    c1, c2, c3 = st.columns(3)
    c1.metric("Weights", f"{mem:,.1f} MB")
    c2.metric("Compute needed", f"{mac_s:,.2f} GMAC/s", kind, delta_color="off")
    c3.metric("Real-time factor (est.)", f"{mac_s / gmacs:.2f}", "must be < 1", delta_color="off")
    st.caption("Rough: RTF ≈ required MAC/s ÷ usable MAC/s. Real speed also depends on memory bandwidth (weights "
               "re-read every frame for small batches), operator support on the NPU, and threading.")


@viz("w19_q15_biquad")
def w19_q15_biquad():
    st.markdown("**Coefficient quantisation.** A narrow low-frequency biquad (e.g. a 100 Hz high-pass or a hum notch) "
                "with coefficients rounded to b bits.")
    bits = st.slider("Coefficient bits (fractional)", 6, 20, 12, key=k("w19q-b"))
    f0 = st.slider("Notch frequency (Hz)", 30, 1000, 50, key=k("w19q-f"))
    b, a = sps.iirnotch(f0, 10, 16000)
    q = 2 ** (bits - 2)
    bq, aq = np.round(b * q) / q, np.round(a * q) / q
    w, h = sps.freqz(b, a, 4096, fs=16000)
    _, hq = sps.freqz(bq, aq, 4096, fs=16000)
    fig = go.Figure()
    fig.add_scatter(x=w, y=20 * np.log10(np.abs(h) + 1e-9), name="float")
    fig.add_scatter(x=w, y=20 * np.log10(np.abs(hq) + 1e-9), name=f"{bits}-bit coefficients")
    show(fig, 260, xaxis_type="log", xaxis_title="Hz", yaxis_title="dB", yaxis_range=[-50, 10])
    poles = np.abs(np.roots(aq))
    st.caption(f"Pole radius {poles.max():.5f} (must be < 1 for stability). Low-frequency filters at high sample rates "
               "have poles very close to z = 1, so coefficient rounding moves or destabilises them — use more bits, "
               "second-order sections, or lattice/other structures.")


@viz("w20_quant")
def w20_quant():
    st.markdown("**int8 weight quantisation: per-tensor vs per-channel.** A layer whose output channels have very "
                "different ranges (common in speech models).")
    spread = st.slider("Range spread between channels (×)", 1, 100, 20, key=k("w20q-s"))
    bits = st.select_slider("Bits", [2, 3, 4, 6, 8], 8, key=k("w20q-b"))
    rng = np.random.default_rng(0)
    W = rng.normal(0, 1, (64, 128)) * np.geomspace(1, spread, 64)[:, None]
    qmax = 2 ** (bits - 1) - 1

    def q(W, scale):
        return np.clip(np.round(W / scale), -qmax - 1, qmax) * scale
    Wt = q(W, np.abs(W).max() / qmax)
    Wc = q(W, np.abs(W).max(1, keepdims=True) / qmax)
    err = lambda A: 10 * np.log10(np.sum(W ** 2, 1) / np.sum((A - W) ** 2, 1))
    fig = go.Figure()
    fig.add_scatter(y=err(Wt), name="per-tensor scale")
    fig.add_scatter(y=err(Wc), name="per-channel scale")
    show(fig, 260, xaxis_title="output channel (small → large range)", yaxis_title="weight SNR (dB)")
    st.caption("With one scale for the whole tensor, small-range channels are crushed into a few levels; per-channel "
               "scales give every channel ~6 dB per bit. That's why per-channel int8 weights are the default.")


@viz("w20_case_studies")
def w20_case_studies():
    rows = [
        ["Wake word on an MCU", "Cortex-M4/M7 or DSP, 256 KB–1 MB RAM", "DS-CNN/CRNN 20–100 k params, int8; MFCC front-end",
         "10–40 ms hop; decision over ~1 s window", "~1–5 mW always-on"],
        ["Hearing-aid noise reduction", "Fixed-point DSP, tens of MHz", "Classical Wiener/LSA on ~20 bands + tiny NN",
         "< 5–10 ms total", "~1 mW budget for all DSP"],
        ["Phone-call noise suppression", "Phone DSP/CPU", "RNNoise/DeepFilterNet-class, 0.1–2 M params",
         "~20–40 ms", "a few % of a core"],
        ["Streaming ASR on Android", "Big CPU cores / NPU", "Zipformer/FastConformer transducer 30–120 M, int8",
         "~100–300 ms partials; final after endpoint", "RTF 0.05–0.2"],
        ["Batch ASR on a phone", "CPU (+GPU)", "Whisper tiny/base/small, int8/int4 (whisper.cpp)",
         "seconds per utterance", "RTF 0.05–0.5"],
        ["On-device voice assistant", "Phone CPU+NPU", "VAD + ASR + 1–4 B LLM (int4) + small TTS",
         "~0.5–1.5 s to first audio", "battery-heavy: LLM dominates"],
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Case", "Hardware", "Model", "Latency", "Power / load"]),
                 hide_index=True, width="stretch")
    st.caption("Typical published or product-class figures, for orientation; your capstone measures the real numbers "
               "on your phone.")
