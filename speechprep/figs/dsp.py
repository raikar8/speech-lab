"""Week 3 figures: poles and zeros, FIR vs IIR, biquads, resampling, filterbanks, adaptive filters."""
from __future__ import annotations

import warnings

from functools import lru_cache

import numpy as np
import plotly.graph_objects as go
import scipy.signal as sps
import streamlit as st
from plotly.subplots import make_subplots

from .. import dsp_tools as D
from .. import signals as S
from .base import play, show, spec_fig, utterance, viz

FS = 16000


def _resp(b, a, fs=FS, n=1024):
    w, H = sps.freqz(b, a, worN=n, fs=fs)
    return w, 20 * np.log10(np.abs(H) + 1e-12), np.unwrap(np.angle(H))


@viz("dsp_pz")
def dsp_pz():
    st.caption("Place one pole pair and one zero pair. The magnitude at each frequency is (distance to zeros) / "
               "(distance to poles): poles near the circle make peaks, zeros on it make nulls.")
    c1, c2, c3, c4 = st.columns(4)
    pr = c1.slider("pole radius r", 0.0, 1.05, 0.95, 0.01, key="pz-pr")
    pf = c2.slider("pole frequency (Hz)", 0, 8000, 1000, 50, key="pz-pf")
    zr = c3.slider("zero radius", 0.0, 1.2, 1.0, 0.01, key="pz-zr")
    zf = c4.slider("zero frequency (Hz)", 0, 8000, 4000, 50, key="pz-zf")
    p = pr * np.exp(1j * 2 * np.pi * pf / FS)
    z = zr * np.exp(1j * 2 * np.pi * zf / FS)
    b = np.real(np.poly([z, np.conj(z)]))
    a = np.real(np.poly([p, np.conj(p)]))
    w, mag, _ = _resp(b, a)
    mag -= mag.max()
    stable = pr < 1
    imp = sps.lfilter(b, a, np.r_[1.0, np.zeros(399)])
    fig = make_subplots(1, 3, subplot_titles=("z-plane", "magnitude (dB, normalised)", "impulse response"),
                        column_widths=[0.28, 0.42, 0.30])
    th = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines", line=dict(color="gray"), showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=[p.real, p.real], y=[p.imag, -p.imag], mode="markers", marker=dict(symbol="x", size=12),
                             name="poles"), 1, 1)
    fig.add_trace(go.Scatter(x=[z.real, z.real], y=[z.imag, -z.imag], mode="markers",
                             marker=dict(symbol="circle-open", size=12), name="zeros"), 1, 1)
    fig.add_trace(go.Scatter(x=w, y=mag, name="|H|"), 1, 2)
    fig.add_trace(go.Scatter(y=np.clip(imp, -50, 50), name="h[n]"), 1, 3)
    fig.update_xaxes(range=[-1.3, 1.3], row=1, col=1)
    fig.update_yaxes(range=[-1.3, 1.3], scaleanchor="x", row=1, col=1)
    fig.update_yaxes(range=[-60, 3], row=1, col=2)
    show(fig, 330)
    if stable:
        bw = -np.log(max(pr, 1e-6)) * FS / np.pi if pr > 0.5 else float("nan")
        st.success(f"Stable (|p| = {pr:.2f} < 1). Resonance near {pf} Hz, 3 dB bandwidth ≈ {bw:.0f} Hz.")
        x = 0.1 * np.random.default_rng(0).standard_normal(FS)
        y = sps.lfilter(b, a, x)
        play(0.3 * y / (np.abs(y).max() + 1e-9), label="white noise through this filter")
    else:
        st.error("Unstable: a pole on or outside the unit circle — the impulse response does not decay "
                 "(clipped to ±50 here).")


@viz("dsp_fir_iir")
def dsp_fir_iir():
    st.caption("The same low-pass spec met by a linear-phase FIR and by IIR designs. Compare cost (multiplies per "
               "sample) and delay.")
    c1, c2, c3 = st.columns(3)
    fc = c1.slider("pass-band edge (Hz)", 1000, 7000, 3400, 100, key="fi-fc")
    tw = c2.slider("transition width (Hz)", 100, 1500, 400, 50, key="fi-tw")
    att = c3.slider("stop-band attenuation (dB)", 30, 90, 60, 5, key="fi-at")
    ntaps, beta = sps.kaiserord(att, tw / (FS / 2))
    ntaps |= 1
    fir = sps.firwin(ntaps, fc + tw / 2, window=("kaiser", beta), fs=FS)
    designs = {f"FIR (Kaiser, {ntaps} taps)": (fir, np.array([1.0]))}
    for name, fn in [("Butterworth", sps.buttord), ("Chebyshev I", sps.cheb1ord), ("Elliptic", sps.ellipord)]:
        order, wn = fn(fc, fc + tw, 1.0, att, fs=FS)
        if name == "Butterworth":
            ba = sps.butter(order, wn, fs=FS)
        elif name == "Chebyshev I":
            ba = sps.cheby1(order, 1.0, wn, fs=FS)
        else:
            ba = sps.ellip(order, 1.0, att, wn, fs=FS)
        designs[f"{name} (order {order})"] = ba
    fig = make_subplots(1, 2, subplot_titles=("magnitude (dB)", "group delay (ms)"))
    rows = []
    for name, (b, a) in designs.items():
        w, mag, _ = _resp(b, a)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _, gd = sps.group_delay((b, a), w=1024, fs=FS)
        fig.add_trace(go.Scatter(x=w, y=mag, name=name), 1, 1)
        keep = w < fc
        fig.add_trace(go.Scatter(x=w[keep], y=gd[keep] / FS * 1000, name=name, showlegend=False), 1, 2)
        macs = len(b) + len(a) - 1
        rows.append({"design": name, "multiplies/sample": macs,
                     "pass-band delay (ms)": f"{gd[keep].min() / FS * 1000:.2f} – {gd[keep].max() / FS * 1000:.2f}"})
    fig.update_yaxes(range=[-att - 30, 5], row=1, col=1)
    show(fig, 340)
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("High-order IIRs printed as one polynomial are only for plotting — implement them as biquads (D2).")


@viz("dsp_biquad")
def dsp_biquad():
    c1, c2, c3, c4 = st.columns(4)
    kind = c1.selectbox("type", D.RBJ_KINDS, key="bq-k")
    f0 = c2.slider("f0 (Hz)", 50, 7000, 1000, 10, key="bq-f")
    q = c3.slider("Q", 0.3, 10.0, 1.0, 0.1, key="bq-q")
    g = c4.slider("gain (dB)", -18, 18, 9, key="bq-g", disabled=kind not in ("peaking", "lowshelf", "highshelf"))
    b, a = D.rbj_biquad(kind, f0, q, g, FS)
    w, mag, _ = _resp(b, a)
    fig = go.Figure(go.Scatter(x=w, y=mag))
    fig.update_xaxes(type="log", title="frequency (Hz)", range=[np.log10(30), np.log10(8000)])
    fig.update_yaxes(title="dB", range=[-30, 20])
    show(fig, 260)
    st.code(f"b = [{b[0]:.6f}, {b[1]:.6f}, {b[2]:.6f}]\na = [1, {a[1]:.6f}, {a[2]:.6f}]", language="python")
    x, _, _ = utterance(2.5, 3)
    c1, c2 = st.columns(2)
    play(x, label="original", where=c1)
    y = D.biquad_df2t(b, a, x)
    play(y / max(1.0, np.abs(y).max() / 0.95), label=f"through the {kind} biquad", where=c2)


@lru_cache(maxsize=8)
def _chirp48():
    t = np.arange(int(1.5 * 48000)) / 48000
    return 0.5 * sps.chirp(t, 100, t[-1], 23000, method="linear")


@viz("dsp_resample")
def dsp_resample():
    st.caption("A 0.1–23 kHz sweep at 48 kHz, taken down to 16 kHz. Without the anti-alias filter everything above "
               "8 kHz folds back as a falling 'ghost' sweep.")
    c1, c2 = st.columns(2)
    taps = c1.select_slider("anti-alias FIR taps", [0, 15, 31, 63, 97, 191], 97, key="rs-t")
    x48 = _chirp48()
    if taps:
        h = D.antialias_fir(3, taps)
        y = D.polyphase_decimate(x48, h, 3)
    else:
        y = x48[::3]
    show(spec_fig(y, 16000, n_fft=512, hop=128, title="after decimation to 16 kHz"), 260)
    c2.metric("filter delay", f"{(taps - 1) / 2 / 48:.2f} ms" if taps else "0 ms")
    play(y, 16000, label="decimated sweep (listen for the falling alias)")
    if taps:
        ref = D.decimate_naive(x48, 3, D.antialias_fir(3, taps))
        st.caption(f"Polyphase vs 'filter then discard': max difference {np.abs(ref - y).max():.1e}, with one third "
                   "of the multiplications.")


@viz("dsp_filterbank")
def dsp_filterbank():
    st.caption("Analysis × synthesis windows must overlap-add to a constant for perfect reconstruction. The synthesis "
               "window's length sets the algorithmic delay; the analysis window sets the frequency resolution.")
    c1, c2, c3 = st.columns(3)
    kind = c1.radio("window pair", ["symmetric sqrt-Hann", "asymmetric low-delay"], key="fb-k")
    N = c2.select_slider("analysis length (samples @16 kHz)", [128, 256, 320, 512], 320, key="fb-n")
    M = c3.select_slider("hop / short half (samples)", [16, 32, 64, 80, 128], 32, key="fb-m",
                         disabled=kind.startswith("sym"))
    if kind.startswith("sym"):
        wa, ws = D.sym_windows(N)
        hop = N // 2
    else:
        M = min(M, N // 2)
        wa, ws = D.asym_windows(N, M)
        hop = M
    x, _, _ = utterance(2.0, 5)
    y, norm = D.wola(x, wa, ws, hop)
    s = slice(N, len(x) - N)
    err = 20 * np.log10(np.abs(y[s] - x[s]).max() / np.abs(x).max() + 1e-16)
    fig = make_subplots(1, 2, subplot_titles=("windows", "Σ wa·ws (must be flat)"))
    fig.add_trace(go.Scatter(y=wa, name="analysis wa"), 1, 1)
    fig.add_trace(go.Scatter(y=ws, name="synthesis ws"), 1, 1)
    fig.add_trace(go.Scatter(y=norm[N:N + 4 * N], name="overlap-add", showlegend=False), 1, 2)
    fig.update_yaxes(range=[0, 2.2], row=1, col=1)
    fig.update_yaxes(range=[0, 1.5], row=1, col=2)
    show(fig, 280)
    c1, c2, c3 = st.columns(3)
    c1.metric("algorithmic delay", f"{D.synthesis_latency(ws) / 16:.1f} ms")
    c2.metric("bin spacing", f"{16000 / N:.0f} Hz")
    c3.metric("reconstruction error", f"{err:.0f} dB")


@lru_cache(maxsize=16)
def _sysid(kind: str, mu_lms: float, mu_nlms: float, lam: float, n: int = 6000):
    h = D.demo_echo_path(64)
    if kind == "white noise":
        x = np.random.default_rng(1).standard_normal(n)
    elif kind == "coloured (AR(1), ρ=0.95)":
        x = D.ar1_noise(n, 0.95, 1)
    else:
        x, _, _ = utterance(n / 16000 + 0.1, 9)
        x = x[:n] / (np.std(x[:n]) + 1e-9)
    out = {}
    for m, mu in [("LMS", mu_lms), ("NLMS", mu_nlms), ("RLS", None)]:
        out[m] = D.system_id(x, h, m.lower(), mu if mu else 0.0, lam)[0]
    return out


@viz("dsp_lms")
def dsp_lms():
    st.caption("Identify a 64-tap echo path. Misalignment ‖h − ŵ‖²/‖h‖² in dB (lower is better); measurement noise "
               "at −40 dB sets the floor.")
    c1, c2, c3, c4 = st.columns(4)
    kind = c1.selectbox("input", ["white noise", "coloured (AR(1), ρ=0.95)", "synthetic speech"], key="lms-in")
    mu_l = c2.select_slider("LMS μ", [0.001, 0.002, 0.005, 0.01, 0.02], 0.005, key="lms-mu")
    mu_n = c3.select_slider("NLMS μ", [0.1, 0.25, 0.5, 1.0, 1.5], 0.5, key="nlms-mu")
    lam = c4.select_slider("RLS λ", [0.99, 0.995, 0.999, 0.9999], 0.999, key="rls-l")
    curves = _sysid(kind, mu_l, mu_n, lam)
    fig = go.Figure()
    t = np.arange(len(next(iter(curves.values())))) / 16
    for k, v in curves.items():
        fig.add_trace(go.Scatter(x=t[::10], y=np.clip(v[::10], -60, 20), name=k))
    fig.update_xaxes(title="time (ms)")
    fig.update_yaxes(title="misalignment (dB)")
    show(fig, 300)
    st.caption("Coloured input slows LMS/NLMS (eigenvalue spread) but not RLS, which costs 64² instead of 2·64 "
               "multiplies per sample. Large NLMS μ converges fast but settles at a higher floor.")
