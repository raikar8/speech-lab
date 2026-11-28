import warnings
import numpy as np
import plotly.graph_objects as go
import scipy.signal as sps
import streamlit as st
from plotly.subplots import make_subplots

from speechprep import dsp_tools as D
from speechprep import signals as S
from speechprep.figs.base import audio_source, noise, play, show, spec_fig, utterance
from speechprep.figures import render
from speechprep.ui import lab_intro

FS = S.SR

lab_intro(3, "Filter designer, resampler & adaptive filters",
          "Three workbenches for the week's tools. **Design**: pick a response type and a design method, see the "
          "pole–zero plot, magnitude and group delay, and hear the filter on speech plus noise. **Resample**: take "
          "48 kHz audio to 16 kHz with and without an anti-alias filter. **Adapt**: run an acoustic echo canceller "
          "(NLMS or RLS) on a far-end talker with optional double-talk, and watch the echo-return-loss enhancement.",
          [("Response / method", "low/high/band-pass or band-stop; Butterworth, Chebyshev, elliptic or windowed FIR."),
           ("Order / taps", "IIR order, or FIR length; more = sharper but costlier (and for FIR, more delay)."),
           ("Noise", "what the filter is asked to remove — engine rumble is low-frequency, hiss broadband."),
           ("Step size μ / λ", "adaptation speed of NLMS / forgetting factor of RLS."),
           ("Double-talk", "the near-end person speaks at the same time — the echo canceller's hardest case.")],
          ["Car noise + 4th-order Butterworth high-pass at 150 Hz: how much rumble goes, and what happens to the voice?",
           "Same spec, elliptic vs FIR: compare the multiplies per sample and the delay.",
           "Resample tab: set taps to 0 and listen to the aliasing. How many taps until it is inaudible?",
           "Adapt tab: turn double-talk on with no freezing — watch ERLE collapse. Then enable the double-talk "
           "detector freeze."])

tab1, tab2, tab3 = st.tabs(["Design a filter", "Resample", "Adapt: echo canceller"])

with tab1:
    x, mask, src = audio_source("lab-flt", 3.0, 4)
    c1, c2 = st.columns(2)
    kind = c1.selectbox("Noise", S.NOISE_KINDS, index=S.NOISE_KINDS.index("car cabin"))
    snr = c2.slider("SNR (dB)", -5, 30, 10)
    y, _ = S.mix_at_snr(x, noise(kind, len(x), 2), snr)
    c1, c2, c3, c4 = st.columns(4)
    btype = c1.selectbox("Response", ["highpass", "lowpass", "bandpass", "bandstop"])
    method = c2.selectbox("Method", ["Butterworth", "Chebyshev I (1 dB)", "Elliptic (1 dB, 60 dB)", "FIR (Hamming)"])
    if btype in ("bandpass", "bandstop"):
        lo, hi = c3.slider("Band edges (Hz)", 50, 7900, (300, 3400))
        wn = [lo, hi]
    else:
        wn = c3.slider("Cut-off (Hz)", 50, 7900, 150)
    if method.startswith("FIR"):
        order = c4.slider("Taps (odd)", 11, 401, 101, 2)
        bb = sps.firwin(order, wn, pass_zero=btype in ("lowpass", "bandstop"), fs=FS)
        sos = sps.tf2sos(bb, [1.0])
        ba = (bb, np.array([1.0]))
        macs = order
    else:
        order = c4.slider("Order", 1, 10, 4)
        if method == "Butterworth":
            sos = sps.butter(order, wn, btype, fs=FS, output="sos")
        elif method.startswith("Cheb"):
            sos = sps.cheby1(order, 1.0, wn, btype, fs=FS, output="sos")
        else:
            sos = sps.ellip(order, 1.0, 60, wn, btype, fs=FS, output="sos")
        ba = sps.sos2tf(sos)
        macs = 5 * len(sos)
    z, p, _ = sps.sos2zpk(sos)
    w, H = sps.sosfreqz(sos, 2048, fs=FS)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, gd = sps.group_delay(ba, w=2048, fs=FS)
    fig = make_subplots(1, 3, subplot_titles=("poles (x) and zeros (o)", "magnitude (dB)", "group delay (ms)"),
                        column_widths=[0.26, 0.42, 0.32])
    th = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines", line=dict(color="gray"), showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=p.real, y=p.imag, mode="markers", marker=dict(symbol="x", size=9), name="poles"), 1, 1)
    fig.add_trace(go.Scatter(x=z.real, y=z.imag, mode="markers", marker=dict(symbol="circle-open", size=9),
                             name="zeros"), 1, 1)
    fig.add_trace(go.Scatter(x=w, y=20 * np.log10(np.abs(H) + 1e-9), name="|H|"), 1, 2)
    ok = np.abs(H) > 0.5
    fig.add_trace(go.Scatter(x=w[ok], y=gd[ok] / FS * 1000, mode="markers", marker=dict(size=3), name="τg (pass-band)"),
                  1, 3)
    fig.update_xaxes(range=[-1.5, 1.5], row=1, col=1)
    fig.update_yaxes(range=[-1.5, 1.5], scaleanchor="x", row=1, col=1)
    fig.update_yaxes(range=[-80, 5], row=1, col=2)
    show(fig, 320)
    stable = np.all(np.abs(p) < 1) if len(p) else True
    c1, c2, c3 = st.columns(3)
    c1.metric("multiplies / sample", macs)
    c2.metric("max |pole|", f"{np.abs(p).max():.4f}" if len(p) else "—", "stable" if stable else "UNSTABLE")
    c3.metric("median pass-band delay", f"{np.median(gd[ok]) / FS * 1000:.2f} ms" if ok.any() else "—")
    out = sps.sosfilt(sos, y)
    c1, c2 = st.columns(2)
    with c1:
        show(spec_fig(y, fmax=8000, title="input"), 240)
        play(y, label="input")
    with c2:
        show(spec_fig(out, fmax=8000, title="filtered"), 240)
        play(out, label="filtered")
    if src == "synthetic":
        st.caption(f"Output SNR against the equally filtered clean speech: "
                   f"{S.snr_db(sps.sosfilt(sos, x), out):.1f} dB (input {snr} dB). A filter cannot separate speech "
                   "from noise in the same band — that is what weeks 13–16 are for.")

with tab2:
    render("dsp_resample")
    st.markdown("**Your own audio at 48 kHz**: the recording is up-sampled to 48 kHz (polyphase interpolation, the "
                "mirror image of decimation) and brought back down; the round trip should be transparent below 7 kHz.")
    x, _, _ = utterance(2.0, 6)
    up = sps.resample_poly(x, 3, 1)
    back = D.polyphase_decimate(up, D.antialias_fir(3, 97), 3)
    lag = 48
    err = S.snr_db(x[:-lag - 10], back[lag:len(x) - 10])
    st.metric("round-trip SNR (48-sample group delay removed)", f"{err:.1f} dB")

with tab3:
    st.markdown("Far-end speech plays from a loudspeaker; the microphone hears it through a room/cabin echo path "
                "(a decaying 256-tap response), plus the near-end talker and some noise. The NLMS/RLS filter "
                "estimates the path and subtracts the predicted echo. **ERLE** = echo power before ÷ after.")
    c1, c2, c3, c4 = st.columns(4)
    alg = c1.radio("Algorithm", ["NLMS", "RLS (64 taps)"])
    mu = c2.slider("NLMS μ", 0.05, 1.5, 0.5, 0.05, disabled=alg != "NLMS")
    dt = c3.checkbox("Double-talk (near-end speaks from 2 s)", True)
    freeze = c4.checkbox("Freeze adaptation during double-talk (oracle DTD)", False)
    n = int(4.0 * FS)
    far, _, _ = utterance(4.2, 11, 110.0)
    far = far[:n]
    near, nmask, _ = utterance(4.2, 12, 210.0)
    near = near[:n] * (np.arange(n) > 2 * FS) * float(dt)
    taps = 256 if alg == "NLMS" else 64
    rng = np.random.default_rng(3)
    h = rng.standard_normal(taps) * np.exp(-np.arange(taps) / (taps / 6))
    h[:8] = 0
    h /= np.linalg.norm(h) * 1.5
    echo = np.convolve(far, h)[:n]
    mic = echo + 0.5 * near + 0.003 * rng.standard_normal(n)
    active = (np.convolve(np.abs(near), np.ones(400) / 400, "same") > 1e-3) if freeze else np.zeros(n, bool)
    w = np.zeros(taps)
    buf = np.zeros(taps)
    e = np.zeros(n)
    P = np.eye(taps) * 100.0
    lam = 0.999
    res_echo = np.zeros(n)
    for i in range(n):
        buf[1:] = buf[:-1]
        buf[0] = far[i]
        yhat = w @ buf
        e[i] = mic[i] - yhat
        res_echo[i] = echo[i] - yhat
        if active[i]:
            continue
        if alg == "NLMS":
            w += mu * e[i] * buf / (1e-4 + buf @ buf)
        else:
            Pb = P @ buf
            k = Pb / (lam + buf @ Pb)
            w += k * e[i]
            P = (P - np.outer(k, Pb)) / lam
    fr = 800
    pe = np.convolve(echo ** 2, np.ones(fr), "valid")[::fr]
    pr = np.convolve(res_echo ** 2, np.ones(fr), "valid")[::fr]
    erle = 10 * np.log10((pe + 1e-9) / (pr + 1e-9))
    fig = go.Figure(go.Scatter(x=np.arange(len(erle)) * fr / FS, y=erle, name="ERLE"))
    if dt:
        fig.add_vrect(x0=2, x1=4, fillcolor="orange", opacity=0.15, line_width=0, annotation_text="double-talk")
    fig.update_xaxes(title="time (s)")
    fig.update_yaxes(title="ERLE (dB)")
    show(fig, 260)
    c1, c2 = st.columns(2)
    play(mic, label="microphone (echo + near end)", where=c1)
    play(e, label="after echo cancellation", where=c2)
    if alg.startswith("RLS"):
        st.caption("RLS is limited to 64 taps here (O(L²) per sample) — too short for this path's tail, so its floor "
                   "is set by the unmodelled tail, not by convergence. That is why long echo cancellers use NLMS in "
                   "the frequency domain.")
