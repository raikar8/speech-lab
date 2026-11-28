"""Figures (filled in below)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .. import signals as S
from .base import heat, k, noise, play, show, spec_fig, utterance, viz, wave_fig  # noqa: F401

import itertools

import pandas as pd

from .. import dsp


@viz("w6_dtw")
def w6_dtw():
    st.markdown("**Dynamic time warping.** The same three vowels spoken slowly and quickly. DTW finds the cheapest "
                "monotonic alignment between their MFCC sequences.")
    speed = st.slider("Second speaker's speed (× first)", 0.5, 2.0, 1.6, key=k("w6d-sp"))
    vs = ["ɑ (father)", "i (beet)", "u (boot)"]
    a = np.concatenate([S.vowel(v, 120, 0.25) for v in vs])
    b = np.concatenate([S.vowel(v, 150, 0.25 / speed) for v in vs])
    A, B = S.mfcc(a)[:, 1:], S.mfcc(b)[:, 1:]
    cost, D, path = dsp.dtw(A, B)
    fig = heat(np.log1p(D).T, title=f"accumulated cost (log) · total {cost:.0f}", xt="frames of slow version",
               yt="frames of fast version")
    pi, pj = zip(*path)
    fig.add_scatter(x=pi, y=pj, mode="lines", line=dict(color="white", width=3), name="best path")
    show(fig, 340)
    st.caption("Where the path is steep, the fast speaker covers several frames while the slow one covers one. "
               "Isolated-word recognisers of the 1970s–80s stored one template per word and picked the template with "
               "the lowest DTW cost.")


@viz("w6_viterbi")
def w6_viterbi():
    st.markdown("**An HMM for one word** (3 left-to-right states). Viterbi finds the best state sequence for the frames.")
    stay = st.slider("Self-loop probability", 0.5, 0.98, 0.85, key=k("w6v-p"))
    rng = np.random.default_rng(0)
    means = np.array([-2.0, 0.5, 2.5])
    true = np.repeat([0, 1, 2], [12, 20, 10])
    obs = means[true] + rng.normal(0, 0.9, len(true))
    log_emit = -0.5 * (obs[:, None] - means[None]) ** 2 / 0.81
    A = np.array([[stay, 1 - stay, 0], [0, stay, 1 - stay], [0, 0, 1.0]])
    path, lp, delta = dsp.viterbi(np.log([1, 1e-12, 1e-12]), np.log(A + 1e-300), log_emit)
    fig = go.Figure()
    fig.add_scatter(y=obs, mode="markers", name="observed feature")
    fig.add_scatter(y=means[path], line_shape="hv", name="Viterbi state → its mean")
    fig.add_scatter(y=means[true], line_shape="hv", line=dict(dash="dot"), name="true state")
    show(fig, 280, xaxis_title="frame", yaxis_title="feature value")
    acc = np.mean(np.array(path) == true)
    st.caption(f"State accuracy {acc:.0%}. Lower self-loop probability lets the path jump states on noise; higher "
               "values act like a duration prior.")


@viz("w6_wer")
def w6_wer():
    c1, c2 = st.columns(2)
    ref = c1.text_input("Reference", "turn on the kitchen lights please", key=k("w6w-r"))
    hyp = c2.text_input("Hypothesis", "turn the kitten lights on please", key=k("w6w-h"))
    s, d, i, ali = dsp.edit_ops(ref.lower().split(), hyp.lower().split())
    n = max(1, len(ref.split()))
    df = pd.DataFrame(ali, columns=["op", "reference", "hypothesis"]).T
    st.dataframe(df, width="stretch")
    st.markdown(f"**WER = (S + D + I) / N = ({s} + {d} + {i}) / {n} = {(s + d + i) / n:.0%}** "
                "— '=' match, S substitution, D deletion, I insertion.")
    st.caption("WER can exceed 100% (many insertions). Always normalise case, punctuation and numbers the same way "
               "for reference and hypothesis — Whisper-style normalisers change WER by several points.")


@viz("w7_ctc_paths")
def w7_ctc_paths():
    st.markdown("**CTC alignments.** With a blank symbol `-`, many frame-level paths collapse to the same text.")
    c1, c2 = st.columns(2)
    word = c1.selectbox("Target", ["cat", "too", "hello"], key=k("w7p-w"))
    T = c2.slider("Frames T", len(word), 9, min(len(word) + 2, 9), key=k("w7p-t"))
    alpha = sorted(set(word)) + ["-"]

    def collapse(p):
        out, prev = [], None
        for ch in p:
            if ch != prev and ch != "-":
                out.append(ch)
            prev = ch
        return "".join(out)
    valid = [p for p in itertools.product(alpha, repeat=T) if collapse(p) == word] if len(alpha) ** T < 3e5 else []
    st.markdown(f"**{len(valid)} valid alignments** of length {T} for *{word}* "
                + ("" if valid or len(alpha) ** T < 3e5 else "(too many to enumerate here)"))
    if valid:
        st.code("\n".join("".join(p) for p in valid[:12]) + ("\n…" if len(valid) > 12 else ""))
    if word == "too":
        st.caption("Repeated letters need a blank between them: 'to-o' → 'too', but 'too' collapses to 'to'.")
    st.caption("CTC's loss is −log of the *sum* of the probabilities of all these paths, computed efficiently by the "
               "forward algorithm instead of enumeration.")


@viz("w7_ctc_trellis")
def w7_ctc_trellis():
    st.markdown("**The CTC forward trellis** for the target 'cat' over 14 frames of (made-up) network outputs.")
    sharp = st.slider("How confident the network is (logit scale)", 0.5, 8.0, 3.0, key=k("w7t-s"))
    rng = np.random.default_rng(1)
    vocab = ["-", "a", "c", "t"]
    T = 14
    plan = [0, 2, 2, 0, 0, 1, 1, 1, 0, 0, 3, 3, 0, 0]
    logits = rng.normal(0, 1, (T, 4))
    logits[np.arange(T), plan] += sharp
    lp = logits - dsp.logsumexp(logits, axis=1)[:, None]
    ll, alpha = dsp.ctc_forward(lp, [2, 1, 3])
    ext = ["-", "c", "-", "a", "-", "t", "-"]
    show(heat(np.exp(alpha).T, y=[f"{i}:{e}" for i, e in enumerate(ext)], title=f"α (prob. of reaching each state) · "
              f"log p(cat|x) = {ll:.2f}", xt="frame", yt="extended label (blanks interleaved)", colorscale="Blues"), 320)
    greedy = "".join(vocab[i] for i in dsp.ctc_greedy(lp))
    st.caption(f"Greedy decoding (argmax per frame, collapse): **{greedy or '∅'}**. The extended sequence has 2U+1 "
               "states; paths may skip a blank only between different letters.")


@viz("w7_rnnt_lattice")
def w7_rnnt_lattice():
    st.markdown("**The transducer (RNN-T) lattice.** Each step either emits a token (move up) or consumes a frame with "
                "blank (move right).")
    T, U = 6, 3
    fig = go.Figure()
    for t in range(T):
        for u in range(U + 1):
            if t + 1 < T:
                fig.add_annotation(x=t + 1, y=u, ax=t, ay=u, xref="x", yref="y", axref="x", ayref="y",
                                   showarrow=True, arrowhead=2, arrowcolor="lightgray")
            if u < U:
                fig.add_annotation(x=t, y=u + 1, ax=t, ay=u, xref="x", yref="y", axref="x", ayref="y",
                                   showarrow=True, arrowhead=2, arrowcolor="steelblue")
    path = [(0, 0), (0, 1), (1, 1), (2, 1), (2, 2), (3, 2), (4, 2), (4, 3), (5, 3)]
    fig.add_scatter(x=[p[0] for p in path], y=[p[1] for p in path], mode="lines+markers",
                    line=dict(color="crimson", width=3), name="one alignment")
    show(fig, 300, xaxis_title="audio frame t →", yaxis_title="tokens emitted u ↑",
         yaxis=dict(tickvals=list(range(U + 1)), ticktext=["∅", "c", "ca", "cat"]))
    st.caption("Unlike CTC, the joint network sees the previous tokens (through the prediction network), so outputs "
               "are not conditionally independent — the model has a built-in language model, and it is naturally "
               "streaming because it only moves forward in time.")


@viz("w7_e2e_compare")
def w7_e2e_compare():
    df = pd.DataFrame([
        ["Hybrid DNN-HMM", "frame posteriors over HMM states (senones)", "needs forced alignments, lexicon, WFST",
         "yes", "strong with LM; complex pipeline"],
        ["CTC", "per-frame tokens + blank, conditionally independent", "none (marginalises alignments)",
         "yes (causal encoder)", "fast, non-autoregressive; weak implicit LM"],
        ["Attention encoder–decoder (LAS, Whisper)", "autoregressive decoder attends over whole input",
         "none", "hard (needs full input or tricks)", "most accurate offline; can hallucinate/loop"],
        ["Transducer (RNN-T, TDT)", "joint of encoder frame × previous tokens", "none (lattice marginalisation)",
         "yes — the on-device standard", "streaming + implicit LM; heavier training memory"],
        ["LLM-decoder ASR (Canary-Qwen, Qwen3-ASR)", "speech encoder → adapter → LLM generates text", "none",
         "limited (chunked)", "top of 2025–26 leaderboards; big, slower"],
    ], columns=["Family", "What the model predicts", "Alignment needs", "Streaming?", "Character"])
    st.dataframe(df, hide_index=True, width="stretch")


@viz("w8_masks")
def w8_masks():
    st.markdown("**Attention masks decide latency.** Each row is a query frame; coloured cells are the frames it may see.")
    c1, c2, c3 = st.columns(3)
    kind = c1.radio("Mask", ["full (offline)", "causal", "chunked", "chunked + left limit"], key=k("w8m-k"))
    chunk = c2.slider("Chunk size (frames)", 1, 16, 4, key=k("w8m-c"))
    fr = c3.select_slider("Encoder frame rate (ms per frame)", [10, 20, 40, 80], 40, key=k("w8m-f"))
    T = 32
    i, j = np.arange(T)[:, None], np.arange(T)[None]
    if kind.startswith("full"):
        M = np.ones((T, T))
        la = "the whole utterance"
    elif kind == "causal":
        M = (j <= i).astype(float)
        la = "0 ms"
    else:
        M = (j // chunk <= i // chunk).astype(float)
        if kind.endswith("left limit"):
            M *= (j // chunk >= i // chunk - 2)
        la = f"up to {(chunk - 1) * fr} ms (avg {(chunk - 1) * fr / 2:.0f} ms)"
    show(heat(M, colorscale=[[0, "white"], [1, "steelblue"]], xt="key frame", yt="query frame",
              title=f"look-ahead: {la}"), 340, yaxis_autorange="reversed")
    st.caption("Chunked attention lets frames see the rest of their chunk (a little future) — the standard compromise "
               "for streaming Conformers and Emformer. Convolution kernels add look-ahead too if they're not causal.")


@viz("w8_specaugment")
def w8_specaugment():
    c1, c2, c3 = st.columns(3)
    F = c1.slider("Frequency mask width F", 0, 30, 15, key=k("w8s-f"))
    Tm = c2.slider("Time mask width T (frames)", 0, 60, 30, key=k("w8s-t"))
    n = c3.slider("Masks of each kind", 0, 3, 2, key=k("w8s-n"))
    x, _, _ = utterance(3.0, 9)
    lm = S.log_mel(x, n_mels=80).T.copy()
    rng = np.random.default_rng(st.session_state.get(k("w8s-seed"), 0))
    for _ in range(n):
        f = rng.integers(0, F + 1); f0 = rng.integers(0, 80 - f + 1); lm[f0:f0 + f] = lm.mean()
        t = rng.integers(0, Tm + 1); t0 = rng.integers(0, lm.shape[1] - t + 1); lm[:, t0:t0 + t] = lm.mean()
    show(heat(lm, title="SpecAugment: masked log-mel (a new random mask every training step)", xt="frame",
              yt="mel band"), 280)
    st.caption("No new audio needed: masking forces the model to use context instead of relying on any single band or "
               "moment. It cut LibriSpeech WER by ~30% relative in 2019 and is still on in almost every recipe.")


@viz("w9_wer_history")
def w9_wer_history():
    st.markdown("**Reported word error rates on two classic benchmarks** (each from the paper cited; setups differ, so "
                "read the trend, not the decimals).")
    swb = pd.DataFrame([[2011, 23.6, "GMM-HMM baseline (Seide et al.)"], [2011, 16.1, "CD-DNN-HMM (Seide et al.)"],
                        [2016, 5.9, "Microsoft (Xiong et al.)"], [2017, 5.5, "IBM (Saon et al.)"],
                        [2017, 5.1, "Microsoft (Xiong et al.)"]], columns=["year", "wer", "system"])
    libri = pd.DataFrame([[2015, 5.33, "Deep Speech 2"], [2019, 2.5, "LAS + SpecAugment + LM"],
                          [2020, 1.9, "Conformer + LM"], [2020, 1.8, "wav2vec 2.0 + LM"],
                          [2020, 1.4, "Conformer + noisy student (Zhang et al.)"],
                          [2022, 2.7, "Whisper large-v2, zero-shot"]], columns=["year", "wer", "system"])
    fig = go.Figure()
    fig.add_scatter(x=swb.year, y=swb.wer, mode="markers+lines", text=swb.system, name="Switchboard (Hub5'00 SWB)")
    fig.add_scatter(x=libri.year, y=libri.wer, mode="markers+lines", text=libri.system, name="LibriSpeech test-clean")
    show(fig, 320, xaxis_title="year", yaxis_title="WER (%)", yaxis_type="log")
    st.caption("Hover for the system. Whisper's 2.7% looks worse than 1.4% but is zero-shot (never trained on "
               "LibriSpeech) — it was far more robust on other domains, which is what leaderboards now measure.")


@viz("w9_ssl")
def w9_ssl():
    st.markdown("**Masked prediction (wav2vec 2.0 / HuBERT idea).** Hide spans of frames; predict what was there "
                "from context.")
    p = st.slider("Mask probability per start frame", 0.0, 0.2, 0.065, step=0.005, key=k("w9s-p"))
    span = st.slider("Span length (frames)", 1, 20, 10, key=k("w9s-l"))
    x, _, _ = utterance(2.0, 12)
    lm = S.log_mel(x, n_mels=64)[::2].T
    rng = np.random.default_rng(0)
    m = np.zeros(lm.shape[1], bool)
    for s in np.where(rng.random(lm.shape[1]) < p)[0]:
        m[s:s + span] = True
    shown = lm.copy()
    shown[:, m] = np.nan
    show(heat(shown, title=f"{m.mean():.0%} of frames masked", xt="frame (20 ms)", yt="band"), 240)
    units = dsp.kmeans(lm.T, 8)
    ids = np.argmin(((lm.T[:, None] - units[None]) ** 2).sum(-1), 1)
    show(go.Figure(go.Scatter(y=ids, mode="markers", marker=dict(color=np.where(m, "crimson", "gray")))), 160,
         yaxis_title="unit id", xaxis_title="frame", title="HuBERT targets: k-means cluster ids (red = must be predicted)")
    st.caption("wav2vec 2.0 picks the true quantised frame among distractors (contrastive); HuBERT predicts cluster "
               "ids like these (then re-clusters the model's own features and repeats). Rule of thumb from the "
               "paper: ~49% of frames end up masked with p = 0.065, span 10.")


@viz("w12_eer")
def w12_eer():
    st.markdown("**Speaker verification scores.** Same-speaker trials vs different-speaker trials.")
    sep = st.slider("How separable the embeddings are", 0.5, 4.0, 2.0, key=k("w10e-s"))
    rng = np.random.default_rng(0)
    tgt = np.tanh(rng.normal(0.25 * sep, 0.18, 2000))
    non = np.tanh(rng.normal(0.0, 0.18, 20000))
    e, th = dsp.eer(tgt, non)
    fig = go.Figure()
    fig.add_histogram(x=tgt, name="same speaker", opacity=0.6, histnorm="probability density", nbinsx=60)
    fig.add_histogram(x=non, name="different speakers", opacity=0.6, histnorm="probability density", nbinsx=60)
    fig.add_vline(x=th, line_dash="dash", annotation_text="EER threshold")
    show(fig, 280, barmode="overlay", xaxis_title="cosine similarity")
    st.caption(f"Equal error rate {e:.1%}: the threshold where false accepts = false rejects. Modern ECAPA/ResNet "
               "embeddings reach ~0.5–1% EER on VoxCeleb1-O.")


@viz("w12_diarization")
def w12_diarization():
    st.markdown("**Diarization = segmentation + embeddings + clustering.** A synthetic 3-speaker conversation.")
    n_clusters = st.slider("Number of clusters chosen", 1, 5, 3, key=k("w10d-k"))
    rng = np.random.default_rng(3)
    centres = rng.normal(0, 1, (3, 16))
    turns = []
    t = 0.0
    for _ in range(14):
        spk = int(rng.integers(3))
        d = rng.uniform(1, 4)
        turns.append((t, t + d, spk))
        t += d + rng.uniform(0.1, 0.6)
    emb = np.array([centres[s] + rng.normal(0, 0.45, 16) for *_, s in turns])
    C = dsp.kmeans(emb, n_clusters, seed=1)
    lab = np.argmin(((emb[:, None] - C[None]) ** 2).sum(-1), 1)
    fig = go.Figure()
    for (a, b, s), l in zip(turns, lab):
        fig.add_shape(type="rect", x0=a, x1=b, y0=1.6, y1=2.4, fillcolor=["#4c78a8", "#f58518", "#54a24b"][s], line_width=0)
        fig.add_shape(type="rect", x0=a, x1=b, y0=0.6, y1=1.4, fillcolor=["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#9d755d"][l], line_width=0)
    show(fig, 220, xaxis_title="time (s)", xaxis_range=[0, t], yaxis=dict(tickvals=[1, 2], ticktext=["system", "truth"],
         range=[0.4, 2.6]))
    st.caption("Colours on the system row are arbitrary labels — diarization metrics (DER) first find the best mapping "
               "between system and true speakers. Wrong cluster counts merge or split speakers.")
