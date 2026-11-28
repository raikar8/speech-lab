"""Frontier watch: what's moving in speech technology as of November 2026."""
import streamlit as st

st.title("Frontier watch — November 2026")
st.markdown("What's changing fast, what to read first, and how to keep up. Items describe public releases and "
            "reports; check the primary source before relying on a number.")
items = [
    ("ASR: big encoders with Transformer/LLM decoders took the top of the leaderboards",
     "Conformer/FastConformer encoders with Transformer decoders — increasingly pretrained LLMs — lead the Hugging Face Open ASR Leaderboard; CTC/TDT models "
     "remain the speed leaders. 2026 releases include Qwen3-ASR (Jan, 0.6 B/1.7 B, 52 languages, LLM forced aligner), "
     "Cohere Transcribe (Mar, 2 B open Conformer encoder–decoder, not an LLM decoder, that took first place on release) and NVIDIA Nemotron 3.5 Transcribe "
     "(Oct, a mixture-of-experts checkpoint combining transcription, translation and speaker attribution). Leading "
     "open models are within about one WER point, so latency, licence, languages and long-form behaviour decide.",
     "Open ASR Leaderboard paper (arXiv 2510.06961); Qwen3-ASR report (arXiv 2601.21337)."),
    ("Speech-to-speech goes mainstream, and full duplex keeps advancing",
     "Real-time speech-to-speech is offered by major platforms (OpenAI's realtime models, Amazon Nova Sonic series, "
     "Google's Live API models). Full-duplex research models followed Moshi — e.g. Block's Dessa (Oct 2026 research "
     "preview, trained only on speech; no weights released). Omni models "
     "(Qwen3-Omni, Qwen3.5-Omni in spring 2026, MiniCPM-o, LongCat-Flash-Omni) take audio, images and video in and "
     "stream speech out.",
     "Moshi (arXiv 2410.00037); Qwen3-Omni (arXiv 2509.17765); Qwen3.5-Omni report (arXiv 2604.15804)."),
    ("Turn-taking is the new VAD problem",
     "End-of-turn detection, backchannels and interruptions decide how natural voice agents feel. Audio and text "
     "end-of-turn models (Smart Turn, LiveKit's turn detector, academic hierarchical EOT models) and benchmarks "
     "(Full-Duplex-Bench, TurnBench) appeared in 2025–26.",
     "Voice Activity Projection (arXiv 2205.09812); Full-Duplex-Bench (arXiv 2503.04721)."),
    ("Universal enhancement: hybrid generative–predictive systems",
     "The ICASSP 2026 URGENT challenge (universal SE across distortions, rates and languages) was won by systems that "
     "fuse a generative branch with a predictive one; a new track evaluates speech-quality assessment because metrics "
     "disagree on generative outputs. Hallucination and data quality are the open problems.",
     "ICASSP 2026 URGENT overview (arXiv 2601.13531)."),
    ("Tokenizers: fewer tokens per second, more semantics per token",
     "12.5 Hz (or lower) streaming codecs with semantic first codebooks (Mimi and successors, MiMo-Audio's tokenizer) "
     "underpin speaking LLMs; single-codebook tokenizers and flow-matching decoders compete with RVQ stacks.",
     "Mimi in the Moshi paper; SpeechTokenizer (arXiv 2308.16692)."),
    ("Cascaded vs end-to-end: the evidence keeps moving",
     "Benchmarks (VoiceBench, WildSpeech-Bench, ESPnet-SDS) found pipelines competitive or better on content quality "
     "and robustness; hybrids (fast duplex onset + cascaded content) are an active direction.",
     "See the 'Cascaded vs end-to-end' page."),
    ("On-device speech",
     "Small ASR (Moonshine, Qwen3-ASR-0.6B, sherpa-onnx Zipformers), small omni/audio models (≤3 B), int4 Whisper via "
     "whisper.cpp, and phone NPUs make offline voice assistants practical; real-time front-ends (AEC, NS, VAD) remain "
     "DSP/real-time engineering.",
     "Weeks 25–26 and the capstone."),
    ("Safety: deepfakes, watermarking, anti-spoofing",
     "Zero-shot cloning from seconds of audio makes voice authentication risky; watermarking (AudioSeal) and "
     "spoof-detection challenges (ASVspoof) matter for any product that synthesises or verifies voices.",
     "ASVspoof (asvspoof.org); AudioSeal (arXiv 2401.17264)."),
]
for title, body, read in items:
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.markdown(body)
        st.caption(f"Start with: {read}")
st.subheader("How to keep current")
st.markdown("- Interspeech, ICASSP, ASRU/SLT proceedings; the **eess.AS** and **cs.SD** arXiv lists.\n"
            "- Leaderboards and challenges: Open ASR Leaderboard, URGENT, CHiME, DNS/AEC challenges, VoiceBench.\n"
            "- Labs' technical reports (Qwen, Kyutai, NVIDIA NeMo, Meta, Google, OpenAI system cards).\n"
            "- Toolkits' release notes: ESPnet, NeMo, k2/sherpa-onnx, SpeechBrain, whisper.cpp.")
