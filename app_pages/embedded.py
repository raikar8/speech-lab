"""Embedded & real-time deployment guide: constraints, latency factors and recipes per technology."""
import pandas as pd
import streamlit as st

from speechprep.figures import render
from speechprep.ui import go_theory, lab_link

st.title("Embedded & real-time deployment guide")
st.markdown(
    "What it takes to make each speech technology run **in real time on a device** — the constraints, where latency "
    "comes from, typical budgets and the techniques that make it fit. Weeks 25–26 teach this in depth; every "
    "technology week ends with an *On the device* section."
)
t1, t2, t3, t4, t5 = st.tabs(["Latency factors", "Per technology", "Constraints & hardware", "Optimisation recipe",
                              "Real-time checklist"])
with t1:
    st.markdown(
        "Every real-time stage's latency = **frame/window** (audio you must collect) + **look-ahead** (future context "
        "the algorithm uses) + **compute** (time to process one block — its p99, not its mean) + **I/O buffering** "
        "(driver/DMA buffers in and out) + **decision logic** (hangover, endpoint timeouts) + **transport** (network, "
        "codec frames, jitter buffers). Algorithmic terms don't shrink with a faster chip.")
    render("w25_latency_terms")
    render("w25_jitter")
with t2:
    rows = [
        ["VAD", "10–32 ms chunk; hangover/min-silence 100–700 ms dominates", "0.1–2 MB (neural) / KBs (classical)",
         "≤0.05 GMAC/s", "stateful streaming, run after AEC, cascade with energy gate, pre-roll ring buffer"],
        ["Wake word", "~1 s decision window; 10–40 ms hop", "20–100 k params int8 (<100 kB)", "~0.001–0.01 GMAC/s",
         "always-on DSP/MCU stage + verifier; FA/h on long negatives"],
        ["Noise suppression", "window (5–20 ms) + look-ahead + compute + I/O; <10 ms hearing aids, 20–40 ms calls",
         "0.1–2 M params", "0.02–0.5 GMAC/s", "band features, causal GRUs, deep filtering, int16 gains"],
        ["AEC", "shares STFT; reference alignment within ms", "filter taps × channels", "few MIPS per channel",
         "frequency-domain adaptive filters, double-talk control, residual echo suppressor"],
        ["Beamforming / dereverb", "one STFT window if shared", "M×M matrices per bin", "low–moderate",
         "share STFT across stages; online WPE"],
        ["Streaming ASR", "chunk (80–320 ms) + right context + emission delay; final after endpoint",
         "30–120 M params int8 (30–120 MB)", "1–5 GMAC/s", "transducer/CTC, chunked attention, caches, VAD gating"],
        ["Batch ASR (Whisper-class)", "seconds per utterance (30 s windows)", "39 M–1.5 B; int8/int4",
         "~1–50 GMAC per s of audio for full 30 s windows (tiny → large); several × more per s of speech when short clips are padded to 30 s", "VAD segmentation, decoder distillation, whisper.cpp"],
        ["TTS", "time to first audio 100–250 ms good", "15 M–1 B", "1–10 GMAC/s (vocoder)",
         "stream by clause, chunked vocoder, keep RTF ≪ 1"],
        ["LLM (cascade)", "prefill + first token; decode is bandwidth-bound", "1–4 B int4 (0.5–2 GB)",
         "≈2·P FLOPs/token", "short prompts, prefix caching, small models, NPU delegates"],
        ["Full-duplex speech LLM", "codec frame (e.g. 80 ms) + model step", "3–10 B+", "2·P × frame rate continuously",
         "server GPU today; distillation and small omni models for devices"],
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Technology", "Latency drivers", "Memory", "Compute", "How to fit it"]),
                 hide_index=True, width="stretch")
    st.caption("Orders of magnitude for planning; see each week's 'On the device' section and measure on your hardware.")
    render("w26_case_studies")
with t3:
    render("w25_chips")
    render("w25_fit")
    st.markdown(
        "- **Memory**: weights + activations (often the MCU limit) + state (RNN, conv caches, KV caches) + audio buffers.\n"
        "- **Bandwidth**: streaming inference re-reads weights every chunk; LLM decoding reads all weights per token.\n"
        "- **Power**: always-on stages must be milliwatts; DRAM traffic costs more energy than arithmetic.\n"
        "- **Thermals**: phones throttle under sustained load — test for 10+ minutes.\n"
        "- **Numerics**: fixed point on DSPs/MCUs (Q15/Q31), int8/int4 on NPUs; keep gains and states at higher precision.")
with t4:
    st.markdown(
        "1. **Architecture first**: causal/streaming design, early subsampling, band processing, separable convolutions.\n"
        "2. **Do less work**: VAD-gate expensive stages, process several frames per call, skip blanks (TDT).\n"
        "3. **Quantise**: int8 per-channel weights (QAT for small models), int4 group-wise for big encoders/LLMs.\n"
        "4. **Prune / distil / low-rank** when needed (structured pruning, decoder distillation like Distil-Whisper).\n"
        "5. **Runtime**: fuse ops, pre-allocate, choose threads, delegate supported ops to NPU — then measure again.")
    render("w26_quant")
with t5:
    st.markdown(
        "- [ ] Audio callback never allocates, locks, logs or does I/O; it copies into a lock-free ring buffer.\n"
        "- [ ] Processing runs at the algorithm's hop on a high-priority thread; ML runs on workers.\n"
        "- [ ] All state (RNN, conv caches, overlap-add buffers) is carried between blocks; streaming == offline in tests.\n"
        "- [ ] Per-block p50/p99/max compute and deadline misses are logged; tested for 10+ minutes for thermals.\n"
        "- [ ] Front-end features match training bit-for-bit (or within ~1e-4).\n"
        "- [ ] Latency budget written down per stage and measured end to end with a monotonic clock.\n"
        "- [ ] Graceful overload: drop or skip work, never block capture; counters for drops.\n"
        "- [ ] Quantised model validated on hard slices (low SNR, quiet talkers, rare words), not just averages.")
    c1, c2, c3 = st.columns(3)
    lab_link("embedded_budget", where=c1)
    lab_link("fixed_point", where=c2)
    if c3.button("Week 25 theory", icon=":material/menu_book:"):
        go_theory(25)
