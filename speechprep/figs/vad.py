"""Figures (filled in below)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .. import signals as S
from .base import heat, k, noise, play, show, spec_fig, utterance, viz, wave_fig  # noqa: F401

from .. import dsp

HOP = 160
FRAME = 400


def _noisy(snr, kind, seed=7, seconds=4.0):
    x, mask, _ = utterance(seconds, seed)
    y, _ = S.mix_at_snr(x, noise(kind, len(x), seed + 1), snr, mask)
    truth = S.frame_labels(mask, FRAME, HOP)
    return x, y, mask, truth


def _truth_shapes(fig, truth, ymin, ymax):
    t = np.arange(len(truth)) * HOP / S.SR
    fig.add_scatter(x=t, y=np.where(truth, ymax, ymin), fill="tozeroy", line=dict(width=0),
                    fillcolor="rgba(0,160,80,0.12)", name="true speech")


@viz("w4_energy")
def w4_energy():
    st.markdown("**Energy VAD.** Speech frames are louder than pauses — until noise fills the pauses.")
    c1, c2, c3 = st.columns(3)
    snr = c1.slider("SNR (dB)", -5, 30, 15, key=k("w4e-snr"))
    kind = c2.selectbox("Noise", S.NOISE_KINDS, index=1, key=k("w4e-n"))
    margin = c3.slider("Threshold above noise floor (dB)", 0.0, 20.0, 6.0, key=k("w4e-m"))
    _, y, _, truth = _noisy(snr, kind)
    dec, e, th = dsp.energy_vad(y, margin_db=margin)
    t = np.arange(len(e)) * HOP / S.SR
    fig = go.Figure()
    _truth_shapes(fig, truth, e.min(), e.max())
    fig.add_scatter(x=t, y=e, name="frame energy (dB)")
    fig.add_hline(y=th, line_dash="dash", annotation_text="threshold")
    fig.add_scatter(x=t, y=np.where(dec, e.max() + 3, np.nan), mode="markers", marker=dict(size=3),
                    name="VAD says speech")
    show(fig, 300, xaxis_title="time (s)", yaxis_title="dB")
    m = dsp.frame_metrics(dec, truth)
    st.caption(f"Recall {m['recall']:.0%} · false alarms {m['false_alarm']:.0%} · F1 {m['f1']:.2f}. "
               "Drop the SNR to 0 dB or pick babble noise and watch it fall apart.")


@viz("w4_zcr")
def w4_zcr():
    st.markdown("**Energy vs zero-crossing rate** per frame (clean speech). Fricatives are quiet but cross zero often.")
    x, mask, segs = utterance(4.0, 3)
    e = dsp.frame_energy_db(x)
    z = dsp.zero_crossing_rate(x)
    lab = np.array(["silence"] * len(e), dtype=object)
    for sg in segs:
        a, b = sg.start // HOP, max(sg.start // HOP + 1, (sg.end - FRAME) // HOP)
        if sg.kind != "silence":
            lab[a:b] = "vowel (voiced)" if sg.kind == "vowel" else "fricative (unvoiced)"
    fig = go.Figure()
    for name in ["silence", "vowel (voiced)", "fricative (unvoiced)"]:
        sel = lab == name
        fig.add_scatter(x=e[sel], y=z[sel], mode="markers", name=name, marker=dict(size=5, opacity=0.6))
    show(fig, 320, xaxis_title="frame energy (dB)", yaxis_title="zero-crossing rate (per sample)")
    st.caption("A pure energy threshold set for vowels misses fricatives; combining energy with ZCR (as in the "
               "Rabiner–Sambur endpoint detector, 1975) catches them.")


@viz("w4_sohn")
def w4_sohn():
    st.markdown("**Sohn's statistical VAD.** Per frame, how much more likely is 'speech + noise' than 'noise alone'?")
    c1, c2 = st.columns(2)
    snr = c1.slider("SNR (dB)", -5, 30, 0, key=k("w4s-snr"))
    kind = c2.selectbox("Noise", S.NOISE_KINDS, index=4, key=k("w4s-n"))
    _, y, _, truth = _noisy(snr, kind)
    llr = dsp.sohn_llr(y)
    e = dsp.frame_energy_db(y)
    n = min(len(llr), len(e), len(truth))
    t = np.arange(n) * HOP / S.SR
    fig = go.Figure()
    _truth_shapes(fig, truth[:n], 0, 1)
    fig.add_scatter(x=t, y=(e[:n] - e[:n].min()) / (np.ptp(e[:n]) + 1e-9), name="energy (scaled)")
    fig.add_scatter(x=t, y=np.clip(llr[:n] / (np.percentile(llr[:n], 99) + 1e-9), 0, 1.2), name="Sohn LLR (scaled)")
    show(fig, 300, xaxis_title="time (s)")
    fa1, hit1, _ = dsp.roc(e[:n], truth[:n])
    fa2, hit2, _ = dsp.roc(llr[:n], truth[:n])
    auc = lambda fa, h: float(np.trapezoid(h[np.argsort(fa)], np.sort(fa)))
    st.caption(f"Area under ROC: energy {auc(fa1, hit1):.2f} vs Sohn {auc(fa2, hit2):.2f}. The likelihood ratio "
               "weights every frequency by its own SNR, so coloured noise (car, pink) hurts it far less at low SNR; "
               "with flat white noise plain energy is already near-optimal, and babble defeats both.")


@viz("w4_roc")
def w4_roc():
    snr = st.slider("SNR (dB)", -5, 25, 0, key=k("w4r-snr"))
    kind = st.selectbox("Noise", S.NOISE_KINDS, index=1, key=k("w4r-n"))
    _, y, _, truth = _noisy(snr, kind, seed=11)
    e = dsp.frame_energy_db(y)
    llr = dsp.sohn_llr(y)
    n = min(len(e), len(llr), len(truth))
    fig = go.Figure()
    for name, sc in [("energy", e[:n]), ("Sohn LLR", llr[:n])]:
        fa, hit, _ = dsp.roc(sc, truth[:n])
        fig.add_scatter(x=fa, y=hit, name=name, mode="lines")
    fig.add_scatter(x=[0, 1], y=[0, 1], name="chance", line=dict(dash="dot", color="gray"))
    show(fig, 320, xaxis_title="false-alarm rate (noise frames called speech)",
         yaxis_title="hit rate (speech frames detected)", title="ROC: every threshold at once")
    st.caption("A VAD is a detector: one threshold is one point on this curve. Products pick the point from the "
               "cost of each error — a wake-word gate wants few misses; a transmission gate wants few false alarms.")


@viz("w4_hangover")
def w4_hangover():
    hang = st.slider("Hangover (frames of 10 ms)", 0, 40, 8, key=k("w4h-h"))
    _, y, _, truth = _noisy(10, "pink", seed=4)
    dec, e, _ = dsp.energy_vad(y, margin_db=9)
    dh = dsp.hangover(dec, hang)
    t = np.arange(len(dec)) * HOP / S.SR
    fig = go.Figure()
    _truth_shapes(fig, truth, 0, 1)
    fig.add_scatter(x=t, y=dec * 0.9, name="raw decision", line_shape="hv")
    fig.add_scatter(x=t, y=dh * 0.7, name=f"with {hang}-frame hangover", line_shape="hv")
    show(fig, 260, xaxis_title="time (s)", yaxis_range=[0, 1.05])
    m0, m1 = dsp.frame_metrics(dec, truth), dsp.frame_metrics(dh, truth)
    st.caption(f"Miss rate {m0['miss']:.0%} → {m1['miss']:.0%}; false alarms {m0['false_alarm']:.0%} → "
               f"{m1['false_alarm']:.0%}. Hangover trades extra 'speech' after each word for not chopping weak "
               "endings (and adds that much delay to end-of-speech detection).")


@viz("w5_hysteresis")
def w5_hysteresis():
    st.markdown("**Turning probabilities into segments** — the logic around every neural VAD (e.g. Silero's iterator).")
    c1, c2, c3, c4 = st.columns(4)
    on = c1.slider("Onset threshold", 0.1, 0.9, 0.5, key=k("w5h-on"))
    off = c2.slider("Offset threshold", 0.05, 0.9, 0.35, key=k("w5h-off"))
    min_sil = c3.slider("Min silence (ms)", 0, 800, 200, step=50, key=k("w5h-sil"))
    min_sp = c4.slider("Min speech (ms)", 0, 500, 150, step=50, key=k("w5h-sp"))
    _, y, _, truth = _noisy(8, "babble", seed=21)
    llr = dsp.sohn_llr(y)
    n = min(len(llr), len(truth))
    prob = 1 / (1 + np.exp(-(llr[:n] - 0.5) * 3))
    prob = np.convolve(prob, np.ones(3) / 3, mode="same")
    segs = dsp.hysteresis_segments(prob, on, off, min_sp // 10, min_sil // 10)
    t = np.arange(n) * HOP / S.SR
    fig = go.Figure()
    _truth_shapes(fig, truth[:n], 0, 1)
    fig.add_scatter(x=t, y=prob, name="speech probability")
    fig.add_hline(y=on, line_dash="dash", annotation_text="on")
    fig.add_hline(y=off, line_dash="dot", annotation_text="off")
    for a, b in segs:
        fig.add_shape(type="rect", x0=a * HOP / S.SR, x1=b * HOP / S.SR, y0=1.02, y1=1.1, fillcolor="crimson",
                      line_width=0)
    show(fig, 300, xaxis_title="time (s)", yaxis_range=[0, 1.12], title=f"{len(segs)} segments (red bars)")
    st.caption("Two thresholds (hysteresis) stop flicker around a single threshold; minimum durations remove clicks "
               "and merge words across short pauses. Every parameter here is a latency/robustness trade-off.")


@viz("w5_endpoint")
def w5_endpoint():
    st.markdown("**The endpointing dilemma.** People pause *inside* turns. How long should a voice agent wait?")
    rng = np.random.default_rng(0)
    within = rng.lognormal(np.log(0.35), 0.6, 4000)   # pauses inside a turn (s), illustrative
    timeout = st.slider("Silence timeout (ms)", 100, 2000, 700, step=50, key=k("w5e-t")) / 1000
    ts = np.linspace(0.1, 2.0, 60)
    cut = [np.mean(within > t_) * 100 for t_ in ts]
    fig = go.Figure(go.Scatter(x=ts * 1000, y=cut, name="turns cut off mid-sentence (%)"))
    fig.add_vline(x=timeout * 1000, line_dash="dash")
    show(fig, 280, xaxis_title="silence timeout (ms) = minimum response delay", yaxis_title="% of pauses mistaken "
         "for end of turn", title=f"timeout {timeout * 1000:.0f} ms → {np.mean(within > timeout):.0%} of mid-turn "
                                    "pauses would trigger a false end")
    st.caption("Illustrative pause distribution (log-normal, median 350 ms). A pure-silence rule can't win: short "
               "timeouts interrupt people, long ones feel sluggish. Human turn gaps are ~200 ms on average, which is "
               "why semantic/prosodic end-of-turn models predict the end instead of waiting for silence.")


@viz("w5_vad_models")
def w5_vad_models():
    import pandas as pd
    df = pd.DataFrame([
        ["Energy + ZCR", "1970s", "threshold rules", "~0", "trivial", "clean, close-talk"],
        ["ITU-T G.729 Annex B", "1996", "features + decision rules", "~0", "tiny (DSP)", "telephony DTX"],
        ["Sohn LR test", "1999", "statistical model per bin", "~0", "1 FFT/frame", "stationary noise"],
        ["WebRTC VAD", "2011", "GMM on 6 sub-band energies", "hundreds", "tiny, fixed point", "real-time calls"],
        ["MarbleNet (NVIDIA)", "2020", "1-D separable CNN", "~88 k", "small", "noisy, frame-level"],
        ["Silero VAD v5", "2024", "CNN + LSTM on STFT", "~1–2 MB file", "<1 ms per 32 ms chunk on a CPU core*", "general purpose, 8/16 kHz"],
        ["pyannote segmentation 3.0", "2023", "SincNet + LSTM, multi-speaker", "~1.5 M", "GPU/CPU offline", "overlap-aware diarization"],
        ["Personal / target-speaker VAD", "2019–", "VAD conditioned on a speaker embedding", "~100 k+", "small", "only the enrolled user"],
        ["End-of-turn models (Smart Turn, LiveKit, VAP)", "2022–", "audio and/or text transformer", "~8 M (Smart Turn v3) to ~0.1–0.5 B (LLM-based text EOT)", "phone/server", "voice agents"],
    ], columns=["System", "Year", "How it decides", "Parameters", "Compute", "Built for"])
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("Approximate sizes from papers, repositories and model cards; *as stated by the Silero authors. "
               "Notice the trend: from hand-set thresholds to learned models — and from 'is there speech?' to "
               "'whose speech?' and 'have they finished?'.")
