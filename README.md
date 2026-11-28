# Speech Lab

A 20-week, day-by-day study app for **speech technology, from "what is sound?" to the state of the art** — voice
activity detection, speech recognition, speech enhancement, text-to-speech, neural codecs, audio LLMs and
full-duplex voice agents — with a strong focus on **real-time and embedded deployment**, ending in an **Android
capstone** you build and test on your phone.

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
| **Roadmap** | 20 weeks in 7 phases with progress and card mastery |
| **Theory by week** | 100 sections (5 per week), each with equations, Graphviz diagrams and **interactive figures with audio** (70 figures), an "On the device" real-time/embedded section, a mini-project and a question bank with model answers |
| **Labs** | 20 interactive labs, each opening with a theory recap and what every control means; record your own voice or upload WAVs |
| **Coding exercises** | 41 from-scratch NumPy/PyTorch exercises with pytest tests and reference solutions (DFT, STFT, MFCC, LPC, VAD, streaming segmenter, DTW, Viterbi, WER, CTC loss & beam search, SpecAugment, streaming masks, LM fusion, EER, DER, Wiener/MMSE gains, min-statistics, SI-SDR, beamforming, GCC-PHAT, NLMS AEC, masks, streaming GRU mask net, PIT, Griffin-Lim, MAS, μ-law, RVQ, audio-LLM adapter, delay pattern, latency logs, ring buffer, real-time block processor, Q15 FIR, int8 quantisation, streaming causal conv) |
| **Review / Self-test / Error log** | Spaced repetition over 161 questions (★ = essentials), timed self-tests with follow-ups, your own mistakes as cards |
| **How it evolved** | Interactive timelines, *then vs now* pipeline diagrams and the lesson of each era for VAD, ASR, enhancement, TTS & codecs and audio LLMs, plus the big picture |
| **Cascaded vs end-to-end** | VAD→ASR→LLM→TTS vs end-to-end/full-duplex speech LLMs: latency, compute, memory, quality, robustness, turn-taking — citing peer-reviewed papers and technical reports only |
| **Embedded deployment guide** | Latency factors, per-technology constraints and budgets, hardware classes, optimisation recipe, real-time checklist |
| **Model atlas** · **Frontier watch** | ~50 landmark systems with sources; what is moving as of November 2026 |
| **Papers** · **Glossary** | 112 primary sources with read tracking and five-line notes; 150 beginner-friendly terms linked to weeks |
| **Android capstone** | Build steps, test protocol, and analysis of the CSV logs your phone produces |
| **Crash course in a week** | The essentials in seven days |

## The plan

| Phase | Weeks | Focus |
|---|---|---|
| 1 Sound & speech foundations | 1–3 | sound, sampling, quantisation, DFT; STFT, mel, MFCC; speech production, hearing, noise, reverberation, echo |
| 2 Voice activity detection | 4–5 | energy/ZCR, Sohn LR, G.729B, WebRTC; neural VAD, streaming segmentation, endpointing, turn-taking, wake words |
| 3 Speech recognition | 6–10 | DTW, HMM-GMM, WFST, WER; DNN-HMM, CTC, LAS, RNN-T/TDT; Conformer & streaming; SSL, Whisper, LLM decoders; speaker & diarization |
| 4 Enhancement & separation | 11–14 | spectral subtraction, Wiener, MMSE, metrics; beamforming, AEC, WPE; DNN masks, real-time models; separation, generative & universal SE |
| 5 Generation & tokens | 15–16 | TTS from formant synthesis to zero-shot cloning; neural codecs, RVQ, semantic tokens |
| 6 Audio LLMs & voice agents | 17–18 | listening LLMs; speech-to-speech, full duplex, cascaded vs end-to-end |
| 7 Embedded speech | 19–20 | real-time audio engineering, latency budgets, fixed point, hardware; quantisation, distillation, runtimes; Android capstone |

Each week: **days 1–5** theory + code + questions, **day 6** lab + mini-project, **day 7** review + timed self-test +
teach-back.

## Android capstone

`android/` is a complete Android Studio project — **Pocket Voice Agent** — a fully on-device, real-time cascaded voice
agent: AudioRecord → lock-free ring buffer → 10 ms DSP thread (own Wiener noise suppressor, Sohn VAD, hysteresis
endpointer) → Whisper on ONNX Runtime (own log-mel front-end and decoding loop) → on-device LLM (MediaPipe) → Android
TTS, with per-stage latency and per-frame real-time health logged to CSV. See [`android/README.md`](android/README.md).

```bash
tools/java-test-shim/run.sh        # run the Android core's unit tests on a plain JDK (no SDK needed)
```

## Exercises and tests

```bash
pytest tests/exercises/test_w07_ctc_loss.py            # test your implementation in exercises/
SPEECHLAB_TARGET=solutions pytest tests/exercises       # check the reference solutions
pytest tests/test_app.py tests/test_content.py          # every page, lab and theory section renders; content checks
python tools/make_stubs.py                              # regenerate missing exercise stubs from solutions/
```

Progress is saved to `progress.json` (git-ignored). Set `SPEECHLAB_PROGRESS=/path/progress.json` to keep it elsewhere.
All audio in the app is synthesised from scratch (source–filter speech with exact ground truth, noise, rooms), so no
datasets are needed; every lab also accepts your microphone or a WAV file.

Content reflects public information up to November 2026; figures for specific systems come from their papers,
technical reports and model cards.

## Repository layout

```
streamlit_app.py        navigation
app_pages/              Today, roadmap, review, mock, error log, theory, exercises, papers, glossary, evolution,
                        compare, embedded, atlas, frontier, capstone, crash, settings
app_pages/labs/         the 20 labs
speechprep/             content loader, plan, progress, SRS, UI helpers; signals.py (synthetic speech, noise, rooms,
                        STFT, features, metrics), dsp.py (reference algorithms), figs/ (the 70 live figures),
                        history.py, voiceagent.py, embedded.py, glossary.py, capstone.py
content/weeks/wNN.md    theory (days 1–5) with ```viz/```dot/```math blocks, project and questions per week
content/reading.md      primary sources per week
exercises/ solutions/ tests/exercises/
android/                Pocket Voice Agent (Android Studio project) + tools/export_whisper_onnx.py
tools/                  make_stubs.py, java-test-shim/ (run Android core tests on a JDK)
```
