"""Milestones for the evolution timelines: (year, name, era, what changed, week to read)."""

ERAS = {
    "VAD": ["Rules & thresholds", "Statistical models", "Neural VAD", "Turn-taking & personalisation"],
    "ASR": ["Templates & DTW", "HMM-GMM + n-gram", "Hybrid DNN-HMM", "End-to-end", "Self-supervised & weakly supervised",
            "LLM decoders"],
    "Speech enhancement": ["Classical DSP", "Arrays & echo", "DNN masking & mapping", "Real-time hybrids",
                           "Generative & universal"],
    "TTS & codecs": ["Formant & concatenative", "Statistical parametric", "Neural autoregressive",
                     "Non-autoregressive & end-to-end", "Codec LMs & flow matching"],
    "Audio LLMs": ["Textless speech LMs", "Encoder + LLM (listening)", "Speaking LLMs", "Full duplex & omni"],
}

MILESTONES = {
    "VAD": [
        (1975, "Rabiner–Sambur endpoint detector", "Rules & thresholds", "Energy + zero-crossing rate with hand-set thresholds find word boundaries.", 4),
        (1996, "ITU-T G.729 Annex B", "Rules & thresholds", "Standardised VAD + DTX + comfort noise for telephony; features + decision boundaries + hangover.", 4),
        (1999, "Sohn likelihood-ratio VAD", "Statistical models", "VAD as hypothesis testing in the STFT domain; per-bin SNR weighting, decision-directed SNR, HMM hangover.", 4),
        (2004, "Long-term spectral divergence", "Statistical models", "Longer context (~100 ms) for stable low-SNR decisions.", 4),
        (2011, "WebRTC VAD", "Statistical models", "GMMs on six sub-band energies in fixed point; open source; still everywhere.", 4),
        (2014, "DNN keyword spotting (Google)", "Neural VAD", "Small DNNs on log-mel frames for always-on detection — the template for neural VAD/KWS.", 5),
        (2019, "Personal VAD", "Turn-taking & personalisation", "VAD conditioned on the user's speaker embedding: ignore TV and other people.", 5),
        (2020, "MarbleNet", "Neural VAD", "~88 k-parameter separable-conv VAD trained on large noisy data.", 5),
        (2021, "Silero VAD", "Neural VAD", "Compact streaming CNN+LSTM VAD with carried state; the default in voice pipelines.", 5),
        (2022, "Voice Activity Projection", "Turn-taking & personalisation", "Predict future voice activity of both speakers → turn shifts and backchannels.", 5),
        (2023, "pyannote segmentation 3.0", "Neural VAD", "Overlap-aware multi-speaker activity with a powerset loss.", 10),
        (2025, "Semantic end-of-turn models", "Turn-taking & personalisation", "Audio/text models (Smart Turn, LiveKit) decide if the user has finished, not just stopped.", 5),
    ],
    "ASR": [
        (1952, "Bell Labs 'Audrey'", "Templates & DTW", "Single-speaker digit recognition from formant patterns.", 6),
        (1978, "Dynamic time warping", "Templates & DTW", "Dynamic programming aligns input and templates spoken at different speeds.", 6),
        (1980, "MFCC features", "HMM-GMM + n-gram", "Mel cepstra become the standard acoustic features for 30 years.", 2),
        (1989, "HMM tutorial (Rabiner)", "HMM-GMM + n-gram", "Statistical acoustic models + n-gram LMs: the noisy-channel formulation.", 6),
        (2002, "WFST decoding (AT&T)", "HMM-GMM + n-gram", "Compose HMM, context, lexicon and LM into one optimised search graph.", 6),
        (2011, "Kaldi", "HMM-GMM + n-gram", "Open toolkit of the HMM era; later home of TDNN/LF-MMI hybrids.", 6),
        (2012, "DNN acoustic models", "Hybrid DNN-HMM", "DNNs replace GMMs: 10–30% relative error reductions across tasks.", 7),
        (2006, "CTC", "End-to-end", "Alignment-free training with a blank symbol and a forward algorithm.", 7),
        (2014, "Deep Speech", "End-to-end", "RNN + CTC trained end to end on thousands of hours.", 7),
        (2016, "Listen, Attend and Spell", "End-to-end", "Attention encoder–decoder: an internal LM, implicit alignment, offline.", 7),
        (2019, "Streaming RNN-T on a phone", "End-to-end", "All-neural, on-device, streaming recognition in Gboard.", 7),
        (2019, "SpecAugment", "End-to-end", "Time/frequency masking: ~30% relative WER gain with no new data.", 8),
        (2020, "Conformer", "End-to-end", "Attention + convolution: the standard speech encoder.", 8),
        (2020, "wav2vec 2.0", "Self-supervised & weakly supervised", "Contrastive masked pre-training; usable ASR from 10 minutes of labels.", 9),
        (2021, "HuBERT / WavLM", "Self-supervised & weakly supervised", "Masked prediction of discrete units; SSL for every speech task.", 9),
        (2022, "Whisper", "Self-supervised & weakly supervised", "680k hours of weakly supervised web data → robust multilingual ASR.", 9),
        (2023, "FastConformer + TDT", "End-to-end", "8× subsampling and duration-skipping decoders: fast accurate ASR.", 8),
        (2025, "Canary-Qwen (LLM decoder)", "LLM decoders", "Conformer encoder + LLM decoder tops the Open ASR Leaderboard.", 9),
        (2026, "Qwen3-ASR · Cohere Transcribe · Nemotron 3.5 Transcribe", "LLM decoders", "Open LLM-decoder recognisers within ~1 WER point of each other.", 9),
    ],
    "Speech enhancement": [
        (1979, "Spectral subtraction", "Classical DSP", "Subtract the average noise power per frequency; musical noise appears.", 11),
        (1984, "MMSE-STSA (Ephraim–Malah)", "Classical DSP", "Statistically optimal amplitude estimator + decision-directed SNR.", 11),
        (2001, "Minimum statistics", "Classical DSP", "Track the noise floor during speech.", 11),
        (1969, "MVDR beamformer", "Arrays & echo", "Distortionless response with adaptive interference nulling.", 12),
        (2010, "WPE dereverberation", "Arrays & echo", "Linear prediction of late reverberation; distortion-free.", 12),
        (2016, "Mask-based neural beamforming", "Arrays & echo", "Networks estimate masks → covariances → MVDR/GEV weights.", 12),
        (2014, "DNN ideal-ratio-mask estimation", "DNN masking & mapping", "Supervised learning on simulated pairs; works on non-stationary noise.", 13),
        (2017, "PIT / deep clustering", "DNN masking & mapping", "Speaker-independent separation solves the permutation problem.", 14),
        (2018, "RNNoise", "Real-time hybrids", "DSP bands + tiny GRU: real-time suppression on one CPU core.", 13),
        (2019, "Conv-TasNet", "DNN masking & mapping", "Learned time-domain filterbank beats ideal T-F masks.", 14),
        (2020, "DCCRN / DNS Challenge", "Real-time hybrids", "Complex networks win the real-time noise-suppression challenge.", 13),
        (2022, "DeepFilterNet", "Real-time hybrids", "ERB gains + deep filtering, full-band, real time.", 13),
        (2023, "SGMSE+ / StoRM", "Generative & universal", "Diffusion in the STFT domain for enhancement and dereverberation.", 14),
        (2023, "TF-GridNet", "DNN masking & mapping", "State-of-the-art separation with full/sub-band attention.", 14),
        (2024, "URGENT challenge", "Generative & universal", "One model for all distortions, rates and languages; hybrid generative–predictive winners.", 14),
    ],
    "TTS & codecs": [
        (1980, "Klatt formant synthesiser", "Formant & concatenative", "Rule-driven source–filter synthesis (DECtalk).", 15),
        (1996, "Unit-selection synthesis", "Formant & concatenative", "Concatenate recorded units by Viterbi over target + join costs.", 15),
        (2009, "HMM-based synthesis (HTS)", "Statistical parametric", "Generate vocoder parameters from HMMs; flexible but buzzy.", 15),
        (2016, "WaveNet", "Neural autoregressive", "Sample-by-sample dilated causal convolutions; near-human quality.", 15),
        (2018, "Tacotron 2", "Neural autoregressive", "Characters → mel with attention + WaveNet vocoder.", 15),
        (2020, "HiFi-GAN", "Non-autoregressive & end-to-end", "Fast GAN vocoder, the default for years.", 15),
        (2021, "FastSpeech 2 / VITS", "Non-autoregressive & end-to-end", "Explicit durations; end-to-end VAE + flow + GAN.", 15),
        (2021, "SoundStream", "Codec LMs & flow matching", "Neural RVQ codec — later the token source for audio LMs.", 16),
        (2022, "EnCodec", "Codec LMs & flow matching", "24 kHz RVQ codec with 1.5–24 kbps; VALL-E's tokens.", 16),
        (2023, "VALL-E", "Codec LMs & flow matching", "TTS as language modelling of codec tokens; zero-shot cloning.", 15),
        (2023, "Voicebox", "Codec LMs & flow matching", "Flow matching with text-guided in-filling.", 15),
        (2024, "Mimi · F5-TTS · CosyVoice 2", "Codec LMs & flow matching", "12.5 Hz streaming tokens; padded-text flow matching; LM + flow hybrids.", 16),
    ],
    "Audio LLMs": [
        (2021, "GSLM", "Textless speech LMs", "Language modelling on HuBERT units — speech without text.", 17),
        (2022, "AudioLM", "Textless speech LMs", "Semantic + acoustic token hierarchy for coherent continuation.", 17),
        (2023, "SpeechGPT", "Speaking LLMs", "LLM vocabulary extended with speech units; chain-of-modality.", 18),
        (2023, "SALMONN / Qwen-Audio", "Encoder + LLM (listening)", "Whisper-style encoders + adapters + LLMs: hearing as a modality.", 17),
        (2024, "Qwen2-Audio", "Encoder + LLM (listening)", "Voice chat and audio analysis with natural-language prompts.", 17),
        (2024, "GPT-4o voice", "Full duplex & omni", "Commercial real-time speech-to-speech (~320 ms average reported).", 18),
        (2024, "Moshi", "Full duplex & omni", "Open full-duplex model: two audio streams + inner monologue; ~200 ms.", 18),
        (2024, "LLaMA-Omni / GLM-4-Voice", "Speaking LLMs", "Streaming speech output from LLM hidden states; interleaved pre-training.", 18),
        (2025, "Qwen2.5-Omni / Kimi-Audio / Step-Audio 2", "Full duplex & omni", "Thinker–Talker and universal audio foundation models.", 18),
        (2025, "Qwen3-Omni", "Full duplex & omni", "Omni model claiming open SOTA on most audio benchmarks it reports.", 17),
        (2026, "Qwen3.5-Omni · full-duplex products", "Full duplex & omni", "Omni models and real-time speech-to-speech services become mainstream.", 18),
    ],
}

# Pipelines then vs now (Graphviz), per technology.
PIPELINES = {
    "VAD": ("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f2f2f2", fontname="Helvetica"];
a [label="frame energy\\n+ ZCR"]; b [label="threshold vs\\nnoise floor"]; c [label="hangover"]; d [label="speech / silence"]; a -> b -> c -> d; }""",
            """digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef5ff", fontname="Helvetica"];
a [label="AEC'd audio"]; b [label="neural VAD\\n(stateful, 32 ms)"]; c [label="hysteresis +\\nmin durations"]; e [label="end-of-turn model\\n(prosody + words)", fillcolor="#ffe9c7"]; d [label="turn events:\\nstart · pause · end · barge-in"];
a -> b -> c -> e -> d; }"""),
    "ASR": ("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f2f2f2", fontname="Helvetica"];
a [label="MFCC+Δ"]; b [label="HMM-GMM\\ntriphones"]; c [label="lexicon"]; d [label="n-gram LM"]; e [label="WFST\\nViterbi decoder"]; f [label="words"];
a -> b -> e -> f; c -> e; d -> e; }""",
            """digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef5ff", fontname="Helvetica"];
a [label="log-mel"]; b [label="Conformer encoder\\n(SSL / weakly supervised)"]; c [label="CTC / TDT head\\n(streaming, fast)"]; d [label="adapter → LLM decoder\\n(accuracy, formatting)", fillcolor="#ffe9c7"]; f [label="text + timestamps"];
a -> b -> c -> f; b -> d -> f; }"""),
    "Speech enhancement": ("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f2f2f2", fontname="Helvetica"];
a [label="STFT"]; b [label="noise PSD\\n(min statistics)"]; c [label="Wiener / MMSE gain"]; d [label="iSTFT"]; a -> c -> d; a -> b -> c; }""",
                           """digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef5ff", fontname="Helvetica"];
a [label="mics + playback ref"]; b [label="AEC · WPE · beamformer\\n(linear, distortion-free)"]; c [label="causal DNN\\n(bands + deep filter)", fillcolor="#ffe9c7"]; e [label="optional generative\\nrestoration (offline)"]; d [label="clean speech"];
a -> b -> c -> d; c -> e -> d [style=dashed]; }"""),
    "TTS & codecs": ("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f2f2f2", fontname="Helvetica"];
a [label="text"]; b [label="rules / unit database"]; c [label="concatenation\\nor formant synthesis"]; d [label="audio"]; a -> b -> c -> d; }""",
                     """digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef5ff", fontname="Helvetica"];
a [label="text + 3 s voice prompt"]; b [label="LM over speech tokens\\nor flow matching", fillcolor="#ffe9c7"]; c [label="codec decoder /\\nneural vocoder"]; d [label="streaming audio"]; a -> b -> c -> d; }"""),
    "Audio LLMs": ("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f2f2f2", fontname="Helvetica"];
a [label="VAD"]; b [label="ASR"]; c [label="text LLM"]; d [label="TTS"]; a -> b -> c -> d; }""",
                   """digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef5ff", fontname="Helvetica"];
a [label="user audio stream"]; b [label="speech LLM\\n(listens & speaks every frame)", fillcolor="#ffe9c7"]; c [label="codec decoder"]; d [label="agent audio stream"]; a -> b -> c -> d; d -> b [style=dashed, label=" own voice"]; }"""),
}

LESSONS = {
    "VAD": "VAD went from 'louder than the background' to 'is this speech?' (learned) to 'is this *my user's* speech, and have they *finished*?' — the last question is now the bottleneck of voice agents.",
    "ASR": "Each step removed a hand-built component: GMMs (2012), then the HMM, lexicon and decision trees (end-to-end), then labelled-data hunger (SSL, weak supervision), and now the separate text decoder (LLM decoders). Streaming and on-device needs kept transducers and CTC alive alongside.",
    "Speech enhancement": "Classical DSP handles stationary noise and linear problems (echo, reverberation, beamforming) without artefacts; deep learning conquered non-stationary noise; generative models restore what was destroyed — at the risk of inventing it. Real-time products combine all three.",
    "TTS & codecs": "Synthesis moved from rules, to recorded units, to statistics, to neural waveforms, to duration-explicit parallel models, to language models over codec tokens — and the codec, born as communication technology, became the tokenizer that lets LLMs speak.",
    "Audio LLMs": "Listening LLMs bolt an audio encoder onto a text LLM; speaking LLMs add speech tokens; full-duplex models drop the notion of turns. Cascades remain the robust, controllable baseline they are measured against.",
}
