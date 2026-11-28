"""Week 17 figures: audiogram + loss simulation, WDRC, comb filtering, feedback, directional microphones."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import scipy.signal as sps
import streamlit as st
from plotly.subplots import make_subplots

from .. import hearing as H
from .. import signals as S
from .base import play, show, spec_fig, utterance, viz


def audiogram_fig(hl, title="audiogram"):
    fig = go.Figure()
    for lo, hi, name in [(-10, 20, "normal"), (20, 40, "mild"), (40, 70, "moderate"), (70, 90, "severe"),
                         (90, 120, "profound")]:
        fig.add_hrect(y0=lo, y1=hi, line_width=0, fillcolor="gray", opacity=0.06 if name != "normal" else 0.15,
                      annotation_text=name, annotation_position="right")
    fig.add_trace(go.Scatter(x=H.AUDIO_FREQS, y=hl, mode="lines+markers", marker=dict(symbol="circle-open", size=10),
                             name="threshold"))
    fig.update_xaxes(type="log", tickvals=list(H.AUDIO_FREQS), title="frequency (Hz)")
    fig.update_yaxes(autorange="reversed", range=[120, -10], title="hearing level (dB HL)")
    fig.update_layout(title=title)
    return fig


def speech_at(db_spl: float, seconds=3.0, seed=1):
    x, _, _ = utterance(seconds, seed)
    return x * 10 ** ((db_spl - H.DB_FS_TO_SPL) / 20) / (S.rms(x) + 1e-12)


@viz("ha_audiogram")
def ha_audiogram():
    c1, c2 = st.columns([1, 1])
    preset = c1.selectbox("Hearing loss", list(H.PRESETS), index=2, key="hag-p")
    smear = c2.slider("spectral smearing (broadened filters)", 0, 6, 2, key="hag-s")
    hl = H.PRESETS[preset]
    show(audiogram_fig(hl, preset), 300)
    x = speech_at(65)
    y = H.simulate_loss(x, hl, smear=smear)
    gain = 10 ** ((70 - H.DB_FS_TO_SPL) / 20) / (S.rms(x) + 1e-12)   # play both at a comfortable level
    c1, c2 = st.columns(2)
    play(x * gain, label="speech at 65 dB SPL, normal hearing", where=c1)
    play(y * gain, label=f"the same through the simulated loss ({preset})", where=c2)
    st.caption("Crude simulation: per-band attenuation by the threshold shift with recruitment (soft parts lose the "
               "most) plus optional smearing. Notice that vowels survive and consonants fade.")


@viz("ha_wdrc")
def ha_wdrc():
    c1, c2, c3, c4 = st.columns(4)
    ct = c1.slider("compression threshold (dB SPL)", 30, 70, 45, key="wd-ct")
    cr = c2.slider("compression ratio", 1.0, 5.0, 2.5, 0.5, key="wd-cr")
    ta = c3.select_slider("attack (ms)", [1, 2, 5, 10, 20], 5, key="wd-ta")
    tr = c4.select_slider("release (ms)", [20, 50, 100, 300, 1000, 3000], 100, key="wd-tr")
    g = 20.0
    lin = np.linspace(20, 100, 81)
    fig = make_subplots(1, 2, subplot_titles=("static input–output curve", "gain over time on speech (one band)"))
    fig.add_trace(go.Scatter(x=lin, y=lin + g, name="linear +20 dB", line=dict(dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=lin, y=H.wdrc_static(lin, g, ct, cr), name=f"WDRC {cr}:1"), 1, 1)
    x = speech_at(65, 2.0, 4)
    x[: len(x) // 2] *= 10 ** (15 / 20)     # loud first half, soft second half
    lev = H.envelope_db(x, ta / 1000, tr / 1000)
    gdb = H.wdrc_static(lev, g, ct, cr) - lev
    t = np.arange(len(x)) / S.SR
    fig.add_trace(go.Scatter(x=t[::40], y=lev[::40], name="input level (dB SPL)"), 1, 2)
    fig.add_trace(go.Scatter(x=t[::40], y=gdb[::40], name="gain (dB)"), 1, 2)
    fig.update_xaxes(title="input (dB SPL)", row=1, col=1)
    fig.update_yaxes(title="output (dB SPL)", row=1, col=1)
    fig.update_xaxes(title="time (s)", row=1, col=2)
    show(fig, 320)
    y = x * 10 ** (gdb / 20)
    norm = 0.3 / (np.abs(y).max() + 1e-9)
    c1, c2 = st.columns(2)
    play(x * 10 ** (g / 20) * norm, label="linear gain (loud half too loud, soft half fine)", where=c1)
    play(y * norm, label="WDRC (levels pulled together)", where=c2)


@viz("ha_comb")
def ha_comb():
    st.caption("Open fit: direct sound + aided sound delayed by d. Equal levels (0 dB) give the deepest notches.")
    c1, c2 = st.columns(2)
    d = c1.slider("processing delay (ms)", 0.5, 20.0, 5.0, 0.5, key="cb-d")
    g = c2.slider("aided path relative to direct (dB)", -20, 10, 0, key="cb-g")
    f = np.linspace(20, 8000, 2000)
    fig = go.Figure(go.Scatter(x=f, y=H.comb_response(d, g, f)))
    fig.update_xaxes(title="frequency (Hz)")
    fig.update_yaxes(title="dB", range=[-40, 12])
    show(fig, 260)
    st.caption(f"Notches at {500 / d:.0f}, {1500 / d:.0f}, {2500 / d:.0f} Hz … spaced {1000 / d:.0f} Hz apart.")
    x, _, _ = utterance(2.5, 2)
    n = int(d / 1000 * S.SR)
    y = x + 10 ** (g / 20) * np.r_[np.zeros(n), x[:len(x) - n]]
    play(0.5 * y / (np.abs(y).max() + 1e-9), label="what the eardrum gets")


@viz("ha_feedback")
def ha_feedback():
    c1, c2 = st.columns(2)
    gain = c1.slider("hearing-aid gain (dB, flat)", 0, 45, 20, key="fb-g")
    afc = c2.slider("feedback canceller attenuation of the path (dB)", 0, 20, 0, key="fb-a")
    h = H.feedback_path() * 10 ** (-afc / 20)
    f, msg = H.msg_db(h)
    loop = gain - msg
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f, y=loop, name="loop gain |G·F| (dB)"))
    fig.add_hline(y=0, line=dict(color="red", dash="dash"), annotation_text="0 dB: oscillation limit")
    fig.update_xaxes(title="frequency (Hz)")
    fig.update_yaxes(title="dB", range=[-50, 15])
    show(fig, 260)
    margin = -loop.max()
    if margin > 0:
        st.success(f"Stable, {margin:.1f} dB margin. Maximum stable gain = {msg.min():.1f} dB at "
                   f"{f[np.argmin(msg)]:.0f} Hz.")
    else:
        st.error(f"Howl: loop gain exceeds 0 dB by {-margin:.1f} dB near {f[np.argmax(loop)]:.0f} Hz.")
    # simulate the closed loop for half a second of speech
    x, _, _ = utterance(1.0, 6)
    x = 0.05 * x
    G = 10 ** (gain / 20)
    hf = H.feedback_path()
    est = H.feedback_path() * (1 - 10 ** (-afc / 20))
    L = len(hf)
    y = np.zeros(len(x))
    buf = np.zeros(L)
    delay = 48
    mic_out = np.zeros(len(x))
    for n in range(len(x)):
        fb = hf @ buf - est @ buf
        e = x[n] + fb
        mic_out[n] = e
        out = G * mic_out[n - delay] if n >= delay else 0.0
        out = np.clip(out, -1, 1)
        y[n] = out
        buf[1:] = buf[:-1]
        buf[0] = out
    play(0.5 * y / max(1.0, np.abs(y).max()), label="aid output (simulated closed loop, clipped at full scale)")


@viz("ha_directional")
def ha_directional():
    c1, c2, c3 = st.columns(3)
    pat = c1.radio("internal delay τ", ["0 (figure-8)", "d/3c (hypercardioid)", "d/c (cardioid)"], key="dir-p")
    f = c2.select_slider("frequency (Hz)", [250, 500, 1000, 2000, 4000], 1000, key="dir-f")
    d = c3.slider("mic spacing (mm)", 5, 20, 10, key="dir-d") / 1000
    tau = {"0": 0.0, "d/3c": d / (3 * 343), "d/c": d / 343}[pat.split()[0]]
    th = np.linspace(0, 360, 361)
    r = H.differential_pattern(th, f, d, tau)
    r_db = 20 * np.log10(r / r.max() + 1e-6)
    fig = go.Figure(go.Scatterpolar(r=np.maximum(r_db, -30) + 30, theta=th, mode="lines"))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 32], tickvals=[0, 10, 20, 30],
                                                 ticktext=["−30", "−20", "−10", "0 dB"])))
    show(fig, 340)
    on_axis = 20 * np.log10(H.differential_pattern(np.array([0.0]), f, d, tau)[0] + 1e-12)
    st.caption(f"On-axis sensitivity vs one omni mic: {on_axis:.1f} dB at {f} Hz — the low-frequency loss that "
               "must be equalised (raising mic noise).")
