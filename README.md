# Speech Lab

A 26-week, day-by-day study app for **speech technology, from "what is sound?" to the state of the art** — voice
activity detection, speech recognition, speech enhancement, hearing devices, measurement and ITU-T testing, speech
coding, text-to-speech, neural codecs, audio LLMs and full-duplex voice agents — with a strong focus on **real-time
and embedded deployment**, ending in two **Android capstones** you build and test on your phone.

Written for people who don't know these technologies yet: every topic starts from first principles, is taught as an
**evolution** (the classic method, what replaced it and why), and is explained with **live figures and audio you can
play** right inside the theory pages.

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## What's inside

| Page | What it does |
|---|---|
| **Today** | Today's tasks (theory section, coding exercise, questions; lab day; review day), streak, catch-up list |
| **Roadmap** | 26 weeks in 8 phases with progress and card mastery |
| **Theory by week** | 130 sections (5 per week), each with equations, Graphviz diagrams, worked examples and **interactive figures with audio** (102 figures), an "On the device" real-time/embedded section, a mini-project and a question bank with model answers |
| **Labs** | 26 interactive labs, each opening with a theory recap and what every control means; record your own voice or upload WAVs |
| **Coding exercises** | 54 from-scratch NumPy/PyTorch exercises with pytest tests and reference solutions — DSP (DFT, STFT, MFCC, LPC, biquads, polyphase resampling, RLS), phonetics (VOT, prosody), VAD and endpointing, DTW, Viterbi, WER, CTC loss & beam search, LM fusion, EER, DER, Wiener/MMSE gains, SI-SDR, beamforming, NLMS AEC, masks, PIT, hearing-aid WDRC and feedback cancelling, listening-test statistics and P.56-style active level, LSF quantisation, ADPCM and packet-loss concealment, Griffin-Lim, MAS, RVQ, audio watermarking, SLU metrics, audio-LLM adapters, ring buffers, Q15 FIR, int8 quantisation |
| **Review / Self-test / Error log** | Spaced repetition over 220 questions (★ = the 133 essentials), timed self-tests with follow-ups, your own mistakes as cards |
| **How it evolved** | Interactive timelines, *then vs now* pipeline diagrams and the lesson of each era for VAD, ASR, enhancement, TTS & codecs and audio LLMs, plus the big picture |
| **Cascaded vs end-to-end** | VAD→ASR→LLM→TTS vs end-to-end/full-duplex speech LLMs: latency, compute, memory, quality, robustness, turn-taking — citing peer-reviewed papers and technical reports only |
| **Embedded deployment guide** | Latency factors, per-technology constraints and budgets, hardware classes, optimisation recipe, real-time checklist |
| **System-design bank** | Nine open design problems (in-car assistant with barge-in, hearing-aid NR, wake word on an MCU, meeting transcription, video-call NS, on-device voice agent, live translation, voice authentication, low-bitrate radio voice): try first, then a reference answer with clarifying questions, architecture, latency budget, trade-offs, failure modes and metrics |
| **Model atlas** · **Frontier watch** | Landmark systems with sources; what is moving as of November 2026 |
| **Papers** · **Glossary** | 152 primary sources with read tracking and five-line notes; 150 beginner-friendly terms linked to weeks |
| **Android capstone** | Build steps, test protocol, analysis of the CSV logs your phone produces, and the neural-NS A/B comparison |
| **Crash course in a week** | The essentials in seven days |

## The plan

| Phase | Weeks | Focus |
|---|---|---|
| 1 Sound, signals & speech foundations | 1–5 | sound, sampling, DFT; STFT, mel, MFCC; the DSP toolkit (filters, multirate, adaptive filters); speech production, hearing, noise, rooms; phonetics, prosody and spectrogram reading |
| 2 Voice activity detection | 6–7 | energy/ZCR, Sohn LR, G.729B, WebRTC; neural VAD, streaming segmentation, endpointing, turn-taking, wake words |
| 3 Speech recognition | 8–12 | DTW, HMM-GMM, WFST, WER; DNN-HMM, CTC, LAS, RNN-T/TDT; Conformer & streaming; SSL, Whisper, LLM decoders; speaker recognition & diarization |
| 4 Enhancement & separation | 13–16 | spectral subtraction, Wiener, MMSE; beamforming, AEC, WPE; DNN masks and real-time models; separation, generative & universal SE |
| 5 Hearing devices & measuring speech | 17–18 | hearing aids under 10 ms (WDRC, feedback, directionality); telephonometry, ITU-T P-series (incl. P.1100/P.1110/P.1120 in-vehicle), objective metrics, listening tests and statistics |
| 6 Coding, synthesis & tokens | 19–21 | G.711 to CELP, EVS, Opus, LC3 and neural codecs; TTS from formants to zero-shot cloning; neural codecs, RVQ, semantic tokens |
| 7 Understanding, audio LLMs & voice agents | 22–24 | SLU, speech translation, paralinguistics, anti-spoofing, watermarking, fairness; listening LLMs; speech-to-speech, full duplex, cascaded vs end-to-end |
| 8 Real-time embedded speech | 25–26 | real-time audio engineering, latency budgets, fixed point, hardware; quantisation, distillation, runtimes; the Android capstones |

Each week: **days 1–5** theory + code + questions, **day 6** lab + mini-project, **day 7** review + timed self-test +
teach-back.

## Android capstones

`android/` is a complete Android Studio project — **Pocket Voice Agent** — a fully on-device, real-time cascaded voice
agent: AudioRecord → lock-free ring buffer → 10 ms DSP thread (noise suppressor, Sohn VAD, hysteresis endpointer) →
Whisper on ONNX Runtime (own log-mel front-end and decoding loop) → on-device LLM (MediaPipe) → Android TTS, with
per-stage latency and per-frame real-time health logged to CSV. See [`android/README.md`](android/README.md).

**Capstone 2 — your own neural noise suppressor.** `android/tools/train_neural_ns.py` trains an RNNoise-style network
(24 band energies + deltas → 2-layer GRU → 24 band gains, 118,776 parameters, ≈12 MMAC/s) on real speech and noise,
compares it with the Wiener baseline on held-out data, and exports a streaming ONNX model with an explicit GRU state.
The app runs it next to the Wiener filter — per turn in A/B mode, with raw/Wiener/neural renders of every utterance
saved for listening — and the capstone page compares WER per suppressor. The Python reference and the Java
implementation are checked against the same test vectors.

```bash
tools/java-test-shim/run.sh        # run the Android core's unit tests on a plain JDK (no SDK needed)
python android/tools/train_neural_ns.py --clean-dir <clean wavs> --noise-dir <noise wavs>   # or --synthetic
```

## Real-model notebooks

`notebooks/` measures real pretrained models with the course's tested evaluation harness
(`speechprep/realmodels.py`): the same mixtures, ground truth, text normaliser, metrics and bootstrap confidence
intervals for every system.

| Notebook | What it compares |
|---|---|
| `01_silero_vad_vs_classical` | Silero VAD vs the week-6 energy and Sohn detectors: AUC/F1 per SNR, ROC, real-time factor |
| `02_asr_whisper_wav2vec2` | Whisper tiny/base and wav2vec 2.0 on LibriSpeech test-clean, clean / noisy / noisy + Wiener, with paired bootstrap tests |
| `03_enhancement_benchmark` | Wiener, MMSE-STSA, the capstone neural NS and any external enhancer (e.g. DeepFilterNet, run in its own environment) on held-out noise: SI-SDR, STOI/ESTOI, LSD |

Notebook 01 is committed with its outputs on MS-SNSD test data. Data: [MS-SNSD](https://github.com/microsoft/MS-SNSD)
(clean and noise, `*_test` folders for evaluation) and [LibriSpeech test-clean](https://www.openslr.org/12). Point the
notebooks at them with `SPEECHLAB_CLEAN_DIR`, `SPEECHLAB_NOISE_DIR` and `SPEECHLAB_LIBRI_DIR`; without data they fall
back to synthetic audio so they always run. Regenerate them with `python tools/make_notebooks.py`.

## Exercises and tests

```bash
pytest tests/exercises/test_w07_ctc_loss.py            # test your implementation in exercises/
SPEECHLAB_TARGET=solutions pytest tests/exercises       # check the reference solutions
pytest tests/test_app.py tests/test_content.py          # every page, lab and theory section renders; content checks
pytest tests/test_neural_ns.py tests/test_realmodels.py # capstone 2 reference code; real-model evaluation harness
python tools/make_stubs.py                              # regenerate missing exercise stubs from solutions/
```

Progress is saved to `progress.json` (git-ignored). Set `SPEECHLAB_PROGRESS=/path/progress.json` to keep it elsewhere.
All audio in the app is synthesised from scratch (source–filter speech with exact ground truth, noise, rooms), so no
datasets are needed for the app; every lab also accepts your microphone or a WAV file. Only the notebooks and the
neural-NS training use real recordings.

Content reflects public information up to November 2026; figures for specific systems come from their papers,
technical reports and model cards.

## Repository layout

```
streamlit_app.py        navigation
app_pages/              Today, roadmap, review, mock, error log, theory, exercises, papers, glossary, evolution,
                        compare, embedded, atlas, frontier, design bank, capstone, crash, settings
app_pages/labs/         the 26 labs
speechprep/             content loader, plan, progress, SRS, UI helpers; signals.py (synthetic speech, noise, rooms,
                        STFT, features, metrics), dsp.py and dsp_tools.py (reference algorithms), figs/ (the 102
                        live figures), phon.py, hearing.py, evaluation.py (WER/quality/listening-test statistics),
                        coding.py, beyond.py, neural_ns.py, realmodels.py, design.py, history.py, voiceagent.py,
                        embedded.py, glossary.py, capstone.py
content/weeks/wNN.md    theory (days 1–5) with ```viz/```dot/```math blocks, project and questions per week
content/reading.md      primary sources per week
exercises/ solutions/ tests/exercises/
notebooks/              real-model benchmarks (generated by tools/make_notebooks.py)
android/                Pocket Voice Agent (Android Studio project); tools/export_whisper_onnx.py,
                        tools/train_neural_ns.py; models/neural_ns/ (trained suppressor + report)
tools/                  make_stubs.py, make_notebooks.py, apptest_smoke.py, java-test-shim/ (Android core tests on a JDK)
```viz/```dot/```math blocks, project and questions per week
content/reading.md      primary sources per week
exercises/ solutions/ tests/exercises/
android/                Pocket Voice Agent (Android Studio project) + tools/export_whisper_onnx.py
tools/                  make_stubs.py, java-test-shim/ (run Android core tests on a JDK)
```

## How it was built

Lessons from building Speech Lab with Claude, and how to run the next version: [docs/RETROSPECTIVE.md](docs/RETROSPECTIVE.md). Instructions for Claude Code: [CLAUDE.md](CLAUDE.md).
