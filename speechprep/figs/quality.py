"""Week 18 figures: level calculator, tolerance masks, metric behaviour, MUSHRA, MOS and WER confidence intervals."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import plotly.graph_objects as go
import scipy.signal as sps
import streamlit as st
from plotly.subplots import make_subplots

from .. import evaluation as E
from .. import signals as S
from .base import play, show, utterance, viz


@viz("qual_levels")
def qual_levels():
    st.caption("From the talker's mouth to the digital samples: a level calculator. 0 dBPa = 94 dB SPL = 1 Pa.")
    c1, c2, c3 = st.columns(3)
    mrp = c1.number_input("talker level at MRP (dBPa)", -20.0, 10.0, -4.7, 0.1, key="ql-mrp")
    dist = c2.slider("microphone distance (cm)", 2.5, 100.0, 50.0, 2.5, key="ql-d")
    sens = c3.number_input("mic sensitivity (dBFS at 94 dB SPL)", -50.0, -10.0, -26.0, 1.0, key="ql-s")
    spl_mrp = mrp + 94
    # free-field point-source approximation from 2.5 cm; real mouths are directional, so this is only indicative
    spl_mic = spl_mrp - 20 * np.log10(dist / 2.5)
    dbfs = sens + (spl_mic - 94)
    c1, c2, c3 = st.columns(3)
    c1.metric("at MRP", f"{spl_mrp:.1f} dB SPL")
    c2.metric(f"at {dist:.1f} cm (point-source estimate)", f"{spl_mic:.1f} dB SPL")
    c3.metric("digital level", f"{dbfs:.1f} dBFS")
    st.caption("The −6 dB per doubling of distance is a free-field point-source approximation; the mouth is "
               "directional and close to the MRP it is not a point source, which is why standards calibrate at "
               "defined positions instead of extrapolating.")


@viz("qual_mask")
def qual_mask():
    st.caption("How a frequency-response requirement is checked: the measured response (normalised) must stay inside "
               "upper and lower limits. The mask drawn here is **illustrative only** — use the exact mask from the "
               "edition of the recommendation (or OEM spec) you test against.")
    c1, c2 = st.columns(2)
    hp = c1.slider("device high-pass corner (Hz)", 50, 400, 120, 10, key="qm-hp")
    hf = c2.slider("high-frequency tilt (dB at 7 kHz)", -15, 10, -3, key="qm-tilt")
    f = np.geomspace(50, 8000, 300)
    b, a = sps.butter(2, hp, "high", fs=16000)
    _, H = sps.freqz(b, a, f, fs=16000)
    resp = 20 * np.log10(np.abs(H)) + hf * np.clip(np.log2(f / 1000) / np.log2(7), 0, None)
    resp -= np.interp(1000, f, resp)
    up_f, up = [100, 200, 5000, 7000, 8000], [4, 4, 4, 6, 6]
    lo_f, lo = [200, 300, 5000, 6300, 7000], [-12, -6, -6, -9, -12]
    up_i, lo_i = np.interp(f, up_f, up), np.interp(f, lo_f, lo, left=-60, right=-60)
    ok = np.all(resp <= up_i + 1e-9) and np.all((resp >= lo_i - 1e-9) | (f < 200) | (f > 7000))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=up_f, y=up, name="upper limit", line=dict(color="red", dash="dash")))
    fig.add_trace(go.Scatter(x=lo_f, y=lo, name="lower limit", line=dict(color="red", dash="dot")))
    fig.add_trace(go.Scatter(x=f, y=resp, name="measured (normalised at 1 kHz)"))
    fig.update_xaxes(type="log", title="frequency (Hz)")
    fig.update_yaxes(title="dB", range=[-30, 12])
    show(fig, 280)
    (st.success if ok else st.error)("Inside the (illustrative) mask." if ok else "Outside the (illustrative) mask.")


@lru_cache(maxsize=4)
def _clean(seed=3):
    x, _, _ = utterance(3.0, seed)
    return x


def _degrade(x, kind, amount, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "white noise":
        return S.mix_at_snr(x, rng.standard_normal(len(x)), 30 - amount)[0]
    if kind == "low-pass (bandwidth)":
        fc = 7500 - amount * 230
        return sps.sosfiltfilt(sps.butter(8, fc, fs=16000, output="sos"), x)
    if kind == "clipping":
        c = 10 ** (-amount / 10)
        return np.clip(x, -c * np.abs(x).max(), c * np.abs(x).max())
    if kind == "over-suppression (spectral holes)":
        X = S.stft(x, 512, 128)
        thr = np.percentile(np.abs(X), 50 + amount * 1.5)
        return S.istft(np.where(np.abs(X) > thr, X, 0), 512, 128, length=len(x))
    if kind == "reverberation":
        return S.reverberate(x, 0.1 + amount * 0.04)[:len(x)]
    raise ValueError(kind)


@lru_cache(maxsize=64)
def _metric_curve(kind):
    x = _clean()
    rows = []
    for a in range(0, 31, 5):
        y = _degrade(x, kind, a)
        q = E.quality_report(x, y)
        rows.append((a, q))
    return rows


@viz("qual_metrics")
def qual_metrics():
    st.caption("Apply one degradation with growing strength and watch how differently the metrics react. None of "
               "them is 'the truth' — they were each built for different degradations.")
    kind = st.selectbox("degradation", ["white noise", "low-pass (bandwidth)", "clipping",
                                        "over-suppression (spectral holes)", "reverberation"], key="qmx-k")
    rows = _metric_curve(kind)
    names = [k for k in rows[0][1] if k != "LSD (dB)"]
    fig = make_subplots(1, len(names), subplot_titles=names)
    for i, k in enumerate(names, 1):
        fig.add_trace(go.Scatter(x=[a for a, _ in rows], y=[q[k] for _, q in rows], showlegend=False), 1, i)
    fig.update_xaxes(title="strength")
    show(fig, 260)
    a = st.slider("listen at strength", 0, 30, 15, 5, key="qmx-a")
    play(_degrade(_clean(), kind, a), label=f"{kind}, strength {a}")
    st.caption("STOI/PESQ appear only when `pystoi` / `pesq` are installed. PESQ is shown for comparison with papers; "
               "ITU-T deleted P.862 in 2024 in favour of POLQA (P.863), which is licensed.")


def _sim_mushra(n_listeners=20, n_items=8, seed=0, n_bad=3):
    rng = np.random.default_rng(seed)
    true = {"hidden reference": 97, "system A": 78, "system B": 72, "anchor 7 kHz": 55, "anchor 3.5 kHz": 25}
    scores = np.zeros((n_listeners, n_items, len(true)))
    for li in range(n_listeners):
        bias = rng.normal(0, 5)
        bad = li < n_bad
        for j, (k, mu) in enumerate(true.items()):
            if bad:
                m, sd = rng.uniform(20, 90), 8
            elif j == 0:          # attentive listeners find the hidden reference and score it near 100
                m, sd = 98, 2.5
            else:
                m, sd = mu + bias, 8
            scores[li, :, j] = np.clip(m + rng.normal(0, sd, n_items), 0, 100)
    return list(true), scores


@viz("qual_mushra")
def qual_mushra():
    st.caption("Simulated MUSHRA test (20 listeners × 8 items). Three careless listeners rate at random; "
               "post-screening on the hidden reference removes them.")
    names, sc = _sim_mushra()
    screen = st.toggle("apply post-screening (reject listeners who rate the hidden reference < 90 on > 15 % of items)",
                       True, key="mu-s")
    keep = E.mushra_postscreen(sc, 0) if screen else np.ones(len(sc), bool)
    fig = go.Figure()
    for j, n in enumerate(names):
        per_listener = sc[keep, :, j].mean(1)
        m, hw = E.mos_ci(per_listener)
        fig.add_trace(go.Box(y=sc[keep, :, j].ravel(), name=n, boxpoints=False))
        fig.add_trace(go.Scatter(x=[n], y=[m], error_y=dict(array=[hw]), mode="markers", marker=dict(color="black"),
                                 showlegend=False))
    fig.update_yaxes(range=[0, 100], title="MUSHRA score")
    show(fig, 320)
    st.caption(f"Listeners kept: {keep.sum()} / {len(keep)}. Black dots: mean ± 95 % CI over listener means.")


@viz("qual_mos_ci")
def qual_mos_ci():
    st.caption("Two systems whose true MOS differs by a chosen amount. How many listeners do you need before the "
               "difference is reliably detected?")
    c1, c2, c3 = st.columns(3)
    delta = c1.slider("true MOS difference", 0.0, 0.6, 0.2, 0.05, key="mc-d")
    n_l = c2.slider("listeners", 4, 64, 16, 4, key="mc-n")
    paired = c3.toggle("paired analysis (same listeners rate both)", True, key="mc-p")
    rng = np.random.default_rng(1)
    sims, ci_a, sig = 400, [], 0
    for s in range(sims):
        lb = rng.normal(0, 0.5, n_l)                       # listener bias, shared by both systems
        a = np.clip(3.5 + lb[:, None] + rng.normal(0, 0.7, (n_l, 8)), 1, 5).mean(1)
        b = np.clip(3.5 + delta + lb[:, None] + rng.normal(0, 0.7, (n_l, 8)), 1, 5).mean(1)
        if paired:
            m, hw = E.mos_ci(b - a)
            sig += (m - hw) > 0
        else:
            ma, ha = E.mos_ci(a)
            mb, hb = E.mos_ci(b)
            sig += (mb - hb) > (ma + ha)
        ci_a.append(E.mos_ci(a)[1])
    c1, c2 = st.columns(2)
    c1.metric("95 % CI half-width of one system's MOS", f"± {np.mean(ci_a):.2f}")
    c2.metric("chance of detecting the difference (power)", f"{100 * sig / sims:.0f} %")
    st.caption("Non-overlapping CIs is a very conservative test; the paired test on per-listener differences removes "
               "the listener bias and needs far fewer listeners.")


@viz("qual_wer_ci")
def qual_wer_ci():
    st.caption("Simulated test set: per-utterance errors are clustered (some utterances are much harder). Compare the "
               "naive binomial CI with the bootstrap CI, and test a claimed improvement.")
    c1, c2, c3 = st.columns(3)
    n_utt = c1.select_slider("utterances", [100, 200, 500, 1000, 2000, 5000], 500, key="wc-n")
    base = c2.slider("system A WER (%)", 2.0, 20.0, 6.0, 0.5, key="wc-b")
    imp = c3.slider("true relative improvement of B (%)", 0, 20, 5, key="wc-i")
    rng = np.random.default_rng(2)
    words = rng.integers(5, 25, n_utt)
    hard = rng.gamma(0.5, 2.0, n_utt)                        # clustered difficulty
    pa = np.clip(base / 100 * hard, 0, 1)
    ea = rng.binomial(words, pa)
    eb = rng.binomial(words, np.clip(pa * (1 - imp / 100), 0, 1))
    wa = ea.sum() / words.sum()
    boots = E._bootstrap_ratio(ea, words, 2000, 0)
    binom = 1.96 * np.sqrt(wa * (1 - wa) / words.sum())
    d, (lo, hi), p = E.paired_bootstrap(ea, eb, words)
    c1, c2, c3 = st.columns(3)
    c1.metric("WER A", f"{100 * wa:.2f} %")
    c2.metric("binomial 95 % CI", f"± {100 * binom:.2f}")
    c3.metric("bootstrap 95 % CI", f"{100 * np.percentile(boots, 2.5):.2f} – {100 * np.percentile(boots, 97.5):.2f}")
    verdict = "significant" if hi < 0 else "not significant"
    st.info(f"B − A = {100 * d:+.2f} % absolute, paired-bootstrap 95 % CI [{100 * lo:+.2f}, {100 * hi:+.2f}] → "
            f"{verdict} (one-sided p ≈ {p:.3f}).")
