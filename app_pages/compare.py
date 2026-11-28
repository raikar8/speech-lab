"""Cascaded VAD → ASR → LLM → TTS vs end-to-end speech LLMs: latency, compute, quality — with the evidence."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from speechprep.ui import go_theory, lab_link, sources
from speechprep.voiceagent import COMPARISON, STAGES_CASCADE, STAGES_E2E, waterfall

st.title("Cascaded vs end-to-end voice agents")
st.markdown(
    "Two ways to build a system you can talk to. A **cascade** chains VAD → ASR → a text LLM → TTS (with an acoustic "
    "front-end before it). An **end-to-end speech LLM** maps audio to audio in one model, and **full-duplex** variants "
    "listen and speak at the same time. This page compares them on the metrics that decide real deployments, citing "
    "peer-reviewed papers and the labs' own technical reports only."
)
st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica"];
subgraph cluster_c { label="Cascaded"; style=rounded; c0 [label="AEC/NS", fillcolor="#e8f7e8"]; c1 [label="VAD +\\nend-of-turn", fillcolor="#ffe9c7"]; c2 [label="streaming ASR", fillcolor="#eef5ff"]; c3 [label="text LLM\\n(tools, guardrails)", fillcolor="#f2f2f2"]; c4 [label="streaming TTS", fillcolor="#f6dcf6"]; c0 -> c1 -> c2 -> c3 -> c4; }
subgraph cluster_e { label="End-to-end / full duplex"; style=rounded; e0 [label="audio in\\n(+ codec / encoder)", fillcolor="#eef5ff"]; e1 [label="speech LLM\\n(text + speech tokens)", fillcolor="#ffd6d6"]; e2 [label="codec decoder\\n→ audio out", fillcolor="#f6dcf6"]; e0 -> e1 -> e2; e2 -> e1 [style=dashed]; }
}""", width="stretch")

t1, t2, t3, t4, t5 = st.tabs(["Side by side", "Latency", "Compute & memory", "Quality & robustness (evidence)",
                              "Which to choose"])
with t1:
    st.dataframe(pd.DataFrame(COMPARISON, columns=["Dimension", "Cascaded", "End-to-end"]), hide_index=True,
                 width="stretch")
with t2:
    st.markdown(
        "**What humans expect.** Across ten languages, the typical gap between turns is around **200 ms** (Stivers et "
        "al., *PNAS* 2009); because planning an utterance takes far longer, listeners must *predict* turn ends "
        "(Levinson & Torreira, 2015). Any system that waits for silence starts behind.\n\n"
        "**Reported end-to-end latencies.** Moshi: 160 ms theoretical (80 ms Mimi frame + 80 ms acoustic delay), "
        "~200 ms in practice on an L4 GPU (Défossez et al., 2024). GPT-4o: audio responses in as little as 232 ms, "
        "~320 ms on average (GPT-4o system card, 2024). LLaMA-Omni: response latency as low as ~226 ms (Fang et al., "
        "ICLR 2025). These numbers usually measure from the end of user speech with fast turn decisions.\n\n"
        "**Cascades** add their stages. A measured on-device cascade (ChipChat, MLX on a Mac Studio M2 Ultra, Apple, 2025) reports "
        "roughly 160 ms for streaming ASR, ~560 ms until the LLM is ready and ~900 ms to first audio. The biggest "
        "avoidable term is usually the end-of-turn wait.")
    c1, c2 = st.columns(2)
    with c1:
        fig, tot = waterfall({k: v[2] for k, v in STAGES_CASCADE.items()}, STAGES_CASCADE, "typical streaming cascade")
        st.plotly_chart(fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
    with c2:
        fig, tot2 = waterfall({k: v[2] for k, v in STAGES_E2E.items()}, STAGES_E2E, "typical end-to-end")
        st.plotly_chart(fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
    lab_link("voice_agent", "Adjust every stage in the Voice-agent latency lab")
with t3:
    st.markdown(
        "Back-of-envelope compute (FLOPs ≈ 2 × parameters per token or frame):\n\n"
        "| | While the user talks | While the agent talks | Memory resident |\n|---|---|---|---|\n"
        "| **Cascade** | VAD (~0.05 GFLOP/s) + streaming ASR (~1–5 GFLOP/s) | LLM prefill once + ~2·P FLOPs per token "
        "(e.g. 3 B → 6 GFLOP/token), TTS ~1–10 GFLOP/s | can load/unload parts; ASR 20–600 M, LLM 1–8 B (int4), TTS "
        "20–500 M |\n"
        "| **Full-duplex E2E** | full model every frame: 2 × 7 B × 12.5 Hz ≈ 175 GFLOP/s (Moshi-size) + codec | same, "
        "continuously | whole model + codec + growing KV cache |\n\n"
        "Consequences: cascades can run their listening stages on a DSP or phone CPU and keep the LLM on the phone "
        "(small, int4) or in the cloud; full-duplex end-to-end models are GPU-class today. Memory-bandwidth limits "
        "(weights read per token or frame) dominate on phones.")
    llm, e2e = st.columns(2)
    p_llm = llm.slider("Cascade LLM (B params)", 0.5, 70.0, 3.0)
    p_e2e = e2e.slider("End-to-end model (B params)", 0.5, 70.0, 7.0)
    talk = st.slider("Fraction of time the agent speaks", 0.0, 1.0, 0.4)
    casc = 0.05 + 3 * (1 - talk) + (2 * p_llm * 3 + 5) * talk
    full = 2 * p_e2e * 12.5 + 5
    fig = go.Figure(go.Bar(x=["cascade", "full-duplex end-to-end"], y=[casc, full], text=[f"{casc:.0f}", f"{full:.0f}"],
                           textposition="outside"))
    st.plotly_chart(fig.update_layout(height=280, yaxis_title="≈ GFLOP per second", margin=dict(l=10, r=10, t=30, b=10)),
                    width="stretch")
with t4:
    st.markdown(
        "- **VoiceBench** (Chen et al., *TACL* 2026): evaluates LLM-based voice assistants on spoken instructions with "
        "speaker, environment and content variations; reports a **significant performance gap between end-to-end voice "
        "assistants and traditional pipelines that combine an ASR system with an LLM**, both overall and in robustness.\n"
        "- **WildSpeech-Bench** (2025): on in-the-wild spoken queries, a naive Whisper-large-v3 + Qwen2.5-7B + TTS "
        "pipeline performed comparably to several end-to-end speech LLMs, consistent with VoiceBench, while GPT-4o-Audio "
        "led overall.\n"
        "- **ESPnet-SDS** (Arora et al., *NAACL* 2025 demo): a unified toolkit for cascaded and end-to-end spoken "
        "dialogue; its analysis found the end-to-end systems tested produced less diverse responses and lower audio "
        "quality than cascaded stacks.\n"
        "- **Full-Duplex-Bench** (Lin et al., *ASRU* 2025): measures pause handling, backchanneling, smooth turn-taking "
        "and interruption handling — the behaviours where full-duplex models have an inherent advantage over "
        "half-duplex cascades, and where models still differ widely.\n"
        "- **Hybrids**: RelayS2S (2026) runs a duplex speech model for an immediate, natural onset while a cascaded "
        "ASR → LLM path generates the higher-quality continuation — evidence that the two are complementary.\n\n"
        "Caveat: benchmarks move fast; 2025–26 omni models (Qwen3-Omni, Qwen3.5-Omni, Kimi-Audio, Step-Audio 2) narrowed "
        "the gap, and results depend on the text LLM used in the cascade.")
with t5:
    st.markdown(
        "| Requirement | Lean towards |\n|---|---|\n"
        "| Tool use, policies, auditing, guardrails, logs | **Cascade** (text in the middle) |\n"
        "| Best reasoning per FLOP; swap in the newest text LLM | **Cascade** |\n"
        "| On-device / offline on a phone or car head unit | **Cascade** with streaming components |\n"
        "| Many languages, custom voices, cloning control | **Cascade** (mix ASR/LLM/TTS) |\n"
        "| Lowest perceived latency, natural overlaps and backchannels | **End-to-end / full duplex** |\n"
        "| Emotion and prosody in and out (companions, coaching, translation) | **End-to-end** |\n"
        "| Both | **Hybrid**: E2E for turn-taking/onset, cascade for content |\n")
    st.markdown("Your capstone measures a real cascade on your phone so you can put numbers next to this table.")
    if st.button("Read week 24", icon=":material/menu_book:"):
        go_theory(24)
sources(["VoiceBench: Benchmarking LLM-Based Voice Assistants",
         "ESPnet-SDS: Unified Toolkit and Demo for Spoken Dialogue Systems",
         "Full-Duplex-Bench: A Benchmark to Evaluate Full-duplex Spoken Dialogue Models on Turn-taking Capabilities",
         "WildSpeech-Bench: Benchmarking End-to-End SpeechLLMs in the Wild",
         "Moshi: a speech-text foundation model for real-time dialogue", "GPT-4o System Card",
         "LLaMA-Omni: Seamless Speech Interaction with Large Language Models",
         "Universals and Cultural Variation in Turn-Taking in Conversation",
         "Timing in Turn-Taking and its Implications for Processing Models of Language"],
        "Primary sources cited on this page")
st.caption("Also cited: ChipChat: Low-Latency Cascaded Conversational Agent in MLX (arXiv 2509.00078, 2025); "
           "RelayS2S (arXiv 2603.23346, 2026).")
