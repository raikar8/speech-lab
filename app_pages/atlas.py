"""Model atlas: landmark systems across VAD, ASR, enhancement, TTS, codecs and audio LLMs."""
import pandas as pd
import streamlit as st

st.title("Model atlas")
st.markdown("Landmark systems you'll hear named in papers and interviews — what each one introduced, and whether you "
            "can run it yourself. Filter by task; follow the link for the primary source.")
A = "https://arxiv.org/abs/"
ROWS = [
    ["WebRTC VAD", 2011, "VAD", "Google", "GMMs on 6 sub-band energies, fixed point", "yes", "https://github.com/wiseman/py-webrtcvad"],
    ["Silero VAD", 2021, "VAD", "Silero", "streaming CNN + LSTM, 32 ms chunks", "yes", "https://github.com/snakers4/silero-vad"],
    ["MarbleNet", 2020, "VAD", "NVIDIA", "~88 k-param separable 1-D CNN", "yes", A + "2010.13886"],
    ["Personal VAD", 2019, "VAD", "Google", "speaker-conditioned 3-class VAD", "no", A + "1908.04284"],
    ["Voice Activity Projection", 2022, "Turn-taking", "KTH", "predict future voice activity of both speakers", "yes", A + "2205.09812"],
    ["Smart Turn", 2025, "Turn-taking", "Pipecat", "audio end-of-turn classifier", "yes", "https://github.com/pipecat-ai/smart-turn"],
    ["Kaldi (TDNN-F)", 2011, "ASR", "JHU et al.", "HMM toolkit; hybrid DNN-HMM, LF-MMI", "yes", "https://www.danielpovey.com/files/2011_asru_kaldi.pdf"],
    ["Deep Speech 2", 2015, "ASR", "Baidu", "RNN + CTC end to end", "no", A + "1512.02595"],
    ["LAS", 2016, "ASR", "Google", "attention encoder–decoder", "no", A + "1508.01211"],
    ["Conformer", 2020, "ASR", "Google", "attention + convolution encoder", "recipes", A + "2005.08100"],
    ["wav2vec 2.0", 2020, "ASR / SSL", "Meta", "contrastive masked SSL", "yes", A + "2006.11477"],
    ["HuBERT", 2021, "ASR / SSL", "Meta", "masked unit prediction", "yes", A + "2106.07447"],
    ["WavLM", 2022, "SSL", "Microsoft", "SSL with utterance mixing; full-stack", "yes", A + "2110.13900"],
    ["Whisper", 2022, "ASR", "OpenAI", "680k h weakly supervised enc–dec", "yes", A + "2212.04356"],
    ["MMS", 2023, "ASR", "Meta", "1,100+ languages, adapters", "yes", A + "2305.13516"],
    ["Zipformer", 2023, "ASR", "k2-fsa", "multi-rate efficient encoder (sherpa-onnx)", "yes", A + "2310.11230"],
    ["Parakeet-TDT", 2023, "ASR", "NVIDIA", "FastConformer + token-and-duration transducer", "yes", A + "2304.06795"],
    ["Moonshine", 2024, "ASR", "Useful Sensors", "edge-oriented ASR, variable-length input", "yes", A + "2410.15608"],
    ["Canary-Qwen-2.5B", 2025, "ASR", "NVIDIA", "FastConformer + Qwen3 LLM decoder", "yes", "https://huggingface.co/nvidia/canary-qwen-2.5b"],
    ["Qwen3-ASR", 2026, "ASR", "Alibaba", "LLM-based ASR (52 langs) + forced aligner", "yes", A + "2601.21337"],
    ["x-vector", 2018, "Speaker", "JHU", "TDNN + statistics pooling embeddings", "recipes", "https://doi.org/10.1109/ICASSP.2018.8461375"],
    ["ECAPA-TDNN", 2020, "Speaker", "Ghent Univ.", "channel attention + attentive pooling", "yes", A + "2005.07143"],
    ["EEND", 2019, "Diarization", "Hitachi", "end-to-end diarization with PIT", "recipes", A + "1909.06247"],
    ["pyannote 3.x", 2023, "Diarization", "pyannote", "powerset segmentation + embedding clustering", "yes", A + "2310.13025"],
    ["RNNoise", 2018, "Enhancement", "Mozilla/Xiph", "DSP bands + tiny GRU, real time", "yes", A + "1709.08243"],
    ["Conv-TasNet", 2019, "Separation", "Columbia", "learned encoder + TCN masks", "yes", A + "1809.07454"],
    ["DCCRN", 2020, "Enhancement", "NWPU / Sogou", "complex CRN, DNS 2020 RT winner", "yes", A + "2008.00264"],
    ["DeepFilterNet", 2022, "Enhancement", "FAU", "ERB gains + deep filtering, full-band RT", "yes", A + "2110.05588"],
    ["TF-GridNet", 2023, "Separation", "CMU / UNIVPM / 42dot (Hyundai)", "full/sub-band attention", "yes", A + "2211.12433"],
    ["SGMSE+", 2023, "Enhancement", "Univ. Hamburg", "score-based diffusion in STFT domain", "yes", A + "2208.05830"],
    ["WaveNet", 2016, "TTS", "DeepMind", "dilated causal conv, sample-level", "no", A + "1609.03499"],
    ["Tacotron 2", 2018, "TTS", "Google", "attention seq2seq to mel + WaveNet", "recipes", A + "1712.05884"],
    ["HiFi-GAN", 2020, "Vocoder", "Kakao", "GAN vocoder, MPD + MSD", "yes", A + "2010.05646"],
    ["FastSpeech 2", 2021, "TTS", "Microsoft", "durations + variance adaptors, parallel", "recipes", A + "2006.04558"],
    ["VITS", 2021, "TTS", "Kakao", "end-to-end VAE + flow + GAN", "yes", A + "2106.06103"],
    ["VALL-E", 2023, "TTS", "Microsoft", "codec LM zero-shot TTS", "no", A + "2301.02111"],
    ["F5-TTS", 2024, "TTS", "SJTU et al.", "flow matching, no duration model", "yes", A + "2410.06885"],
    ["SoundStream", 2021, "Codec", "Google", "RVQ neural codec, streaming", "via Lyra v2 (TFLite)", A + "2107.03312"],
    ["EnCodec", 2022, "Codec", "Meta", "RVQ codec 1.5–24 kbps", "yes", A + "2210.13438"],
    ["DAC", 2023, "Codec", "Descript", "improved RVQGAN, 44.1 kHz", "yes", A + "2306.06546"],
    ["Mimi", 2024, "Codec", "Kyutai", "12.5 Hz streaming, semantic first codebook", "yes", A + "2410.00037"],
    ["GSLM", 2021, "Audio LLM", "Meta", "textless LM on HuBERT units", "yes", A + "2102.01192"],
    ["AudioLM", 2022, "Audio LLM", "Google", "semantic + acoustic token hierarchy", "no", A + "2209.03143"],
    ["SALMONN", 2023, "Audio LLM", "Tsinghua / ByteDance", "Whisper + BEATs + Q-Former + LLM", "yes", A + "2310.13289"],
    ["Qwen2-Audio", 2024, "Audio LLM", "Alibaba", "encoder + LLM, voice chat", "yes", A + "2407.10759"],
    ["Moshi", 2024, "Speech-to-speech", "Kyutai", "full duplex, inner monologue", "yes", A + "2410.00037"],
    ["GPT-4o voice", 2024, "Speech-to-speech", "OpenAI", "native real-time audio", "no", A + "2410.21276"],
    ["LLaMA-Omni", 2024, "Speech-to-speech", "ICT/CAS", "streaming speech decoder on LLM", "yes", A + "2409.06666"],
    ["GLM-4-Voice", 2024, "Speech-to-speech", "Zhipu", "12.5 Hz tokens, interleaved pre-training", "yes", A + "2412.02612"],
    ["Qwen2.5-Omni", 2025, "Omni", "Alibaba", "Thinker–Talker streaming speech", "yes", A + "2503.20215"],
    ["Kimi-Audio", 2025, "Audio LLM", "Moonshot", "universal audio foundation model", "yes", A + "2504.18425"],
    ["Qwen3-Omni", 2025, "Omni", "Alibaba", "omni-modal, streaming speech out", "yes", A + "2509.17765"],
]
df = pd.DataFrame(ROWS, columns=["System", "Year", "Task", "Organisation", "Key idea", "Open weights/code", "Source"])
c1, c2 = st.columns([2, 1])
tasks = c1.multiselect("Task", sorted(df.Task.unique()))
q = c2.text_input("Search", "")
view = df[df.Task.isin(tasks)] if tasks else df
if q:
    view = view[view.apply(lambda r: q.lower() in " ".join(map(str, r)).lower(), axis=1)]
st.dataframe(view.sort_values("Year"), hide_index=True, width="stretch",
             column_config={"Source": st.column_config.LinkColumn(display_text="open"),
                            "Year": st.column_config.NumberColumn(format="%d")})
st.caption("'recipes' = no official weights but open training recipes exist (ESPnet, NeMo, SpeechBrain, k2).")
