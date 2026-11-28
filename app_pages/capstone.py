"""Android capstone: what to build, how to test it, and analysis of your phone's logs."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from speechprep import capstone as C
from speechprep.ui import go_theory
from speechprep.voiceagent import STAGES_CASCADE, waterfall

st.title("Android capstone — Pocket Voice Agent")
st.markdown(
    "A real-time, on-device **cascaded voice agent** for your Android phone: capture → your own noise suppressor → "
    "VAD → endpointer → Whisper (ONNX Runtime) → on-device LLM → TTS, with every stage timestamped. The source is in "
    "the repository's `android/` folder; its README has the build steps, the model export script and the test "
    "protocol. This page analyses the CSV files the app writes.")
t1, t2, t4, t3 = st.tabs(["Build & test", "Analyse my session", "Capstone 2: neural NS A/B", "Questions to answer"])
with t1:
    st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica"];
mic [label="AudioRecord\\n16 kHz float", fillcolor="#f2f2f2"]; rb [label="SPSC ring\\nbuffer", fillcolor="#f2f2f2"];
ns [label="Wiener NS\\n(week 13)", fillcolor="#e8f7e8"]; vad [label="Sohn VAD\\n(week 6)", fillcolor="#ffe9c7"]; ep [label="endpointer\\n(week 7)", fillcolor="#ffe9c7"];
asr [label="Whisper ONNX\\nown log-mel + greedy\\n(weeks 9–11)", fillcolor="#eef5ff"]; llm [label="MediaPipe LLM\\nor fallback"]; tts [label="Android TTS\\n(week 20)", fillcolor="#f6dcf6"];
csv [label="turns.csv\\nperf.csv", shape=note, fillcolor="#fff"];
mic -> rb -> ns -> vad -> ep -> asr -> llm -> tts; ep -> csv [style=dashed]; tts -> csv [style=dashed]; }""", width="stretch")
    st.markdown(
        "1. Open `android/` in Android Studio, sync, run on your phone (Android 8+).\n"
        "2. Export Whisper-tiny.en with `android/tools/export_whisper_onnx.py` and `adb push` it to the app's "
        "`files/models/whisper/` folder; optionally push a Gemma `.task` model to `files/models/llm/model.task`.\n"
        "3. Run sessions A–F from the protocol (baseline, noise, NS-for-ASR, endpoint sweep, platform FX, LLM off), "
        "10 turns each.\n"
        "4. *Copy last session CSVs to Downloads*, transfer them to this computer, and upload them in the next tab.")
    st.markdown("**What is real-time here:** the capture thread and the 10 ms DSP thread never allocate or block; "
                "ASR/LLM/TTS run on a worker thread. `perf.csv` proves it: p99 frame time and deadline misses per "
                "second.")
    if st.button("Read week 26 (capstone section)", icon=":material/menu_book:"):
        go_theory(26, 5)
with t2:
    up = st.file_uploader("turns.csv from the app", type="csv", key="cap-turns")
    upp = st.file_uploader("perf.csv from the app (optional)", type="csv", key="cap-perf")
    if up is None:
        st.info("No file yet — showing **synthetic example data** so you can see the analysis. Upload your own "
                "turns.csv to replace it.")
        df = C.example_turns()
    else:
        df = C.load_turns(up.getvalue())
    s = C.summary(df)
    st.dataframe(s.round(0), hide_index=True, width="stretch")
    if not s.empty:
        med = {r.stage: r["p50 ms"] for _, r in s.iterrows() if r.stage != "total"}
        fig, total = waterfall(med, STAGES_CASCADE, "median per stage (your phone)")
        st.plotly_chart(fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
        dom = max(med, key=med.get)
        st.markdown(f"**Dominant stage: {dom}** ({med[dom]:.0f} ms median). Total speech end → first audio: "
                    f"**{total:.0f} ms** (published end-to-end systems: ~160–320 ms; tuned cascades ~0.5–1 s).")
    if "asr_rtf" in df and df.asr_rtf.notna().any():
        st.metric("Whisper real-time factor (median)", f"{df.asr_rtf.median():.2f}",
                  f"{df.asr_ms.median():.0f} ms for {df.audio_ms.median():.0f} ms of audio", delta_color="off")
    cols = [c for c in ["turn", "transcript", "reply", "end-of-turn wait", "ASR", "LLM first token", "TTS first audio",
                        "total", "timeout_ms", "ns_on", "ns_type", "platform_fx"] if c in df]
    st.dataframe(df[cols], hide_index=True, width="stretch")
    st.subheader("WER of your transcripts")
    st.caption("Type what you actually said for each turn (one line per turn, in order).")
    refs = st.text_area("References", height=120, key="cap-refs")
    if refs.strip() and "transcript" in df:
        from speechprep.dsp import wer
        import re
        norm = lambda x: re.sub(r"[^a-z0-9' ]", " ", str(x).lower())
        lines = [l for l in refs.splitlines() if l.strip()]
        w = [wer(norm(r), norm(h)) for r, h in zip(lines, df.transcript.fillna(""))]
        st.metric("Mean WER", f"{100 * sum(w) / max(1, len(w)):.1f}%", f"{len(w)} turns", delta_color="off")
    if upp is not None:
        perf = pd.read_csv(upp)
        fig = go.Figure()
        for c in ["p50_us", "p99_us", "max_us"]:
            fig.add_scatter(x=perf.second, y=perf[c], name=c)
        fig.add_hline(y=10000, line_dash="dash", annotation_text="10 ms deadline")
        st.plotly_chart(fig.update_layout(height=300, xaxis_title="second", yaxis_title="µs per 10 ms frame",
                                          margin=dict(l=10, r=10, t=30, b=10)), width="stretch")
        st.markdown(f"Deadline misses: **{int(perf.deadline_misses.sum())}** over {len(perf)} s · ring drops: "
                    f"**{int(perf.ring_dropped.max()) if 'ring_dropped' in perf else 0}** · front-end load "
                    f"≈ **{perf.mean_us.mean() / 100:.1f}%** of one core's real-time budget.")
with t4:
    st.markdown(
        "**Capstone 2 — train your own RNNoise-style suppressor and race it against the Wiener filter on the phone.**\n\n"
        "1. Train: `python android/tools/train_neural_ns.py --clean-dir <clean wavs> --noise-dir <noise wavs>` (or "
        "`--synthetic` with no data). It prints SI-SDR/STOI against the Wiener baseline, exports `neural_ns.onnx` "
        "(streamed one 10 ms frame at a time with an explicit GRU state) and writes test vectors that the Android core "
        "test checks bit for bit against the Java framing.\n"
        "2. `adb push neural_ns.onnx` to `files/models/neural_ns/` (the app's status line shows the exact path).\n"
        "3. In the app choose **A/B: alternate every turn** and tick **Save each utterance as WAV**. Every turn is "
        "recognised with the other suppressor, and each utterance is also saved as `_raw`, `_wiener` and `_neural` "
        "renders of the *same* audio for listening.\n"
        "4. Upload `turns.csv` below with your references to compare WER per suppressor, and the WAV renders to "
        "listen side by side.")
    st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fillcolor="#eef5ff"];
x [label="10 ms hop", fillcolor="#f2f2f2"]; stft [label="320-pt STFT\\n(shared)"]; f [label="24 band log-energies\\n+ deltas (48)"];
gru [label="GRU 96 → GRU 96\\n→ 24 sigmoid gains\\n(ONNX Runtime)", fillcolor="#e8f7e8"]; w [label="Wiener DD gain\\n(161 bins)", fillcolor="#ffe9c7"];
i [label="interpolate to\\n161 bins, floor"]; o [label="iSTFT + OLA"];
x -> stft -> f -> gru -> i -> o; stft -> w -> o [style=dashed, label="Wiener mode"]; }""", width="stretch")
    up2 = st.file_uploader("turns.csv from an A/B session", type="csv", key="cap-ab")
    df2 = C.load_turns(up2.getvalue()) if up2 is not None else C.example_turns()
    if up2 is None:
        st.caption("Showing synthetic example data (alternating suppressors) until you upload a session.")
    refs2 = st.text_area("What you actually said, one line per turn (optional, for WER)", height=100, key="cap-ab-refs")
    lines2 = [l for l in refs2.splitlines() if l.strip()]
    ab = C.ab_summary(df2, lines2 or None)
    if ab.empty:
        st.warning("This turns.csv has no ns_type column — record it with the updated app.")
    else:
        st.dataframe(ab.round(2), hide_index=True, width="stretch")
        st.caption("A handful of turns gives wide confidence intervals; for a real comparison record 30+ turns per "
                   "suppressor in the same noise and use the paired test from week 18.")
    wavs = st.file_uploader("A/B renders (turnNNN_raw.wav, turnNNN_wiener.wav, turnNNN_neural.wav)", type="wav",
                            accept_multiple_files=True, key="cap-ab-wavs")
    if wavs:
        from speechprep import signals as S
        cols = st.columns(min(3, len(wavs)))
        for i, f in enumerate(sorted(wavs, key=lambda f: f.name)):
            x, _ = S.read_wav(f.getvalue())
            with cols[i % len(cols)]:
                st.caption(f"{f.name} · blind SNR estimate {C.snr_estimate_db(x):.1f} dB")
                st.audio(f.getvalue(), format="audio/wav")
    with st.expander("Why the neural suppressor might lose — and what to try"):
        st.markdown(
            "* **Data mismatch**: trained on synthetic speech or a narrow noise set, it will not generalise to your "
            "voice and your car. Train on real clean speech (e.g. VCTK/LibriSpeech-derived sets) and noises like yours.\n"
            "* **Capacity vs latency**: 24 bands cannot remove noise *between* harmonics; RNNoise adds a pitch "
            "comb filter and PercepNet/DeepFilterNet add deep filtering for exactly this reason.\n"
            "* **ASR vs ears**: it may sound better yet raise WER (week 15 D5) — compare both columns.\n"
            "* **Compute**: check perf.csv — the network costs ~0.12 M multiply-accumulates per 10 ms frame (≈12 MMAC/s) plus ONNX Runtime call overhead.")
with t3:
    st.markdown(
        "1. Which stage dominates your latency, and by how much would a semantic end-of-turn model change the total?\n"
        "2. What is the p99 frame time of the front-end and how many deadline misses did you get? Did it change "
        "after 10 minutes (thermal throttling)?\n"
        "3. Whisper-tiny's RTF on your phone — float vs int8? What's the trade-off in WER?\n"
        "4. In noise (session B vs C): does feeding Whisper the enhanced audio help or hurt WER? Explain with week 15.\n"
        "5. Endpoint sweep: plot cut-offs vs response delay; which timeout would you ship?\n"
        "6. Compare your total with Moshi/GPT-4o's published latencies and with VoiceBench's quality findings: would "
        "you replace this cascade with an end-to-end model on a phone in 2026? Why or why not?")
