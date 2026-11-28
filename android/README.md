# Pocket Voice Agent — Speech Lab capstone (Android)

A fully on-device, real-time **cascaded voice agent** you build in Android Studio and test on your phone.

```
mic (AudioRecord 16 kHz, float) ─► lock-free ring buffer ─► 10 ms real-time DSP thread:
      noise suppressor: own Wiener (week 13) or own neural GRU (capstone 2) ─► Sohn LR VAD (week 6)
      ─► hysteresis endpointer (week 7)
                                               │ turn end
                                               ▼  worker thread
      Whisper ASR on ONNX Runtime (own log-mel + greedy decoding, weeks 9–11)
      ─► on-device LLM (MediaPipe LLM Inference, Gemma .task) or rule-based fallback
      ─► Android TextToSpeech (week 20)
Every boundary is timestamped (monotonic clock) → turns.csv; per-second front-end health → perf.csv
```

Everything in `core/` is plain Java with no Android dependencies (FFT, noise suppressor, VAD, endpointer, Whisper
front-end, tokenizer, decoding loop, stats). Its unit tests run on any JDK; the Whisper log-mel matches Hugging Face's
`WhisperFeatureExtractor` to < 2·10⁻³.

## 1. Build and install

1. Install **Android Studio** (Ladybug 2024.2 or newer; it bundles JDK 17).
2. *File → Open* → this `android/` folder. Let Gradle sync (it downloads AGP 8.7.3, Gradle 8.9, ONNX Runtime
   1.20.0 and MediaPipe tasks-genai 0.10.24). If the MediaPipe version can't be resolved, set the newest version from
   <https://mvnrepository.com/artifact/com.google.mediapipe/tasks-genai> in `app/build.gradle.kts`.
3. Enable *Developer options → USB debugging* on the phone, connect it, press **Run ▶**. Grant microphone access.
4. Optional: run the core unit tests — *right-click `app/src/test` → Run 'Tests'* (or `./gradlew test`).

Requirements: Android 8.0 (API 26) or newer, arm64 phone recommended; ~200 MB free for Whisper tiny, ~600 MB–1.5 GB for
an LLM.

## 2. Put the models on the phone

The app reads models from its own external files folder (no storage permission needed):
`/sdcard/Android/data/com.raikar.pocketvoice/files/models/`. Launch the app once so the folders are created.

**Whisper (required for ASR)** — export on your PC with the script in `tools/` (verified against PyTorch):

```bash
pip install torch transformers onnx onnxscript onnxruntime scipy
python tools/export_whisper_onnx.py --model openai/whisper-tiny.en --out whisper_tiny_en            # float32, ~150 MB
python tools/export_whisper_onnx.py --model openai/whisper-tiny.en --out whisper_tiny_en_int8 --int8   # ~40 MB
python tools/export_whisper_onnx.py --model openai/whisper-tiny.en --out whisper_tiny_en --check my16k.wav  # optional check
adb push whisper_tiny_en/. /sdcard/Android/data/com.raikar.pocketvoice/files/models/whisper/
```

The folder must contain `encoder_model.onnx`, `decoder_model.onnx`, `vocab.json` and `added_tokens.json`.
`whisper-base.en` also works (slower, more accurate). Multilingual checkpoints work too (the prompt adds
`<|en|><|transcribe|>`).

**LLM (optional)** — download a MediaPipe-compatible Gemma model (e.g. *Gemma 3 1B IT, int4* `.task` from the
LiteRT community on Hugging Face or Kaggle; accept the licence), rename it `model.task`, and:

```bash
adb push model.task /sdcard/Android/data/com.raikar.pocketvoice/files/models/llm/model.task
```

Without it, a rule-based responder answers (so you can test VAD/ASR/TTS latency alone). Restart the app after
copying models; the status line says what was loaded.

## 3. The test protocol (10 turns per session)

Use a quiet room unless stated. Speak a short request, wait for the reply, repeat. Press *Stop session* after 10
turns, then *Copy last session CSVs to Downloads* (or `adb pull /sdcard/Android/data/com.raikar.pocketvoice/files/sessions/`).

| Session | Settings | What you learn |
|---|---|---|
| A · baseline | own NS on, platform FX off, timeout 700 ms, LLM on | the full waterfall; dominant stage |
| B · noise | as A, with a fan/TV/traffic noise at ~1 m; tick *Save WAVs* | VAD robustness; ASR errors in noise |
| C · NS for ASR | as B but untick *Feed ASR the enhanced audio* | does enhancement help or hurt Whisper? (week 15) |
| D · endpoint sweep | timeouts 300, 500, 900, 1200 ms (2–3 turns each, include a mid-sentence pause) | cut-offs vs response delay (week 7) |
| E · platform FX | platform FX on (VOICE_COMMUNICATION) | phone AEC/NS/AGC vs your own NS |
| F · LLM off | remove/rename model.task | how much the LLM dominates latency |

Then open the **Android capstone** page in the Speech Lab app, upload `turns.csv` and `perf.csv`, and answer the
questions there. Keep a note of the phone model and Android version.

## 4. What the files contain

`turns.csv` — one row per turn, times in ms since session start:
`speech_start, speech_end` (frames where the VAD saw speech start/end), `endpoint` (turn end decided),
`asr_done`, `llm_first_token`, `llm_done`, `tts_first_audio` (TTS `onStart`), `audio_ms`, `asr_ms`, `asr_rtf`,
`llm_tokens`, settings, `transcript`, `reply`, `ns_type` (`wiener` or `neural` — which suppressor processed the turn).

`perf.csv` — one row per second of the real-time thread: mean/p50/p99/max compute per 10 ms frame (µs), deadline
misses (> 10 ms), ring-buffer drops.

## 5. Capstone 2 — your own neural noise suppressor

Train an RNNoise-style suppressor, run it on the phone next to the Wiener filter, and find out which one your ears
and Whisper prefer.

```
10 ms hop ─► 320-point STFT (shared with the Wiener path)
   ─► 24 triangular band log-energies + their deltas (48 features)
   ─► Linear(48→96)+tanh ─► GRU(96) ─► GRU(96) ─► Linear(96→24) ─► sigmoid      (ONNX Runtime, 1 thread)
   ─► 24 band gains interpolated to 161 bins, −15 dB floor ─► iSTFT + overlap-add
118,776 parameters · ≈0.12 M multiply-accumulates per frame (≈12 MMAC/s) · no look-ahead beyond the 10 ms framing
```

**1. Train (on a PC, CPU is enough).** A trained model is already in `models/neural_ns/` (see its `report.json` and
`README.md` for the data, the held-out results and the licences). To train your own:

```bash
pip install torch onnx onnxruntime scipy soundfile pystoi
git clone https://github.com/microsoft/MS-SNSD        # clean_train (VCTK), noise_train, clean_test, noise_test
python tools/train_neural_ns.py --clean-dir MS-SNSD/clean_train --noise-dir MS-SNSD/noise_train \
       --val-clean-dir MS-SNSD/clean_test --val-noise-dir MS-SNSD/noise_test --steps 1500   # the shipped model (~7 min on 2 cores)
python tools/train_neural_ns.py --synthetic --steps 300     # 2-minute smoke test without any data
```

It mixes speech and noise on the fly (SNR −5…30 dB plus some nearly clean input, random level and tilt), trains on
`sqrt(gain)` errors with a 4th-power penalty (as RNNoise does), prints SI-SDR/STOI per input SNR for noisy / Wiener /
neural on the **held-out** speakers and noise files, exports `neural_ns.onnx` (one frame per call, GRU state as an
explicit input/output, checked against PyTorch) and writes `neural_ns_ref.bin`, test vectors that
`CoreTest.neuralNsMatchesPythonReference` replays through the Java framing. Copy that file to
`app/src/test/resources/` when you retrain.

**2. Install the model.**

```bash
adb push models/neural_ns/neural_ns.onnx /sdcard/Android/data/com.raikar.pocketvoice/files/models/neural_ns/
```

Restart the app; the status line says *Neural NS loaded* (or where it looked).

**3. Test protocol (sessions G–H).** Keep *Own noise suppressor* ticked, choose *A/B: alternate every turn*, tick
*Feed ASR the enhanced audio* and *Save each utterance as WAV*. The CSV export button copies only the CSVs; fetch the
WAVs with `adb pull /sdcard/Android/data/com.raikar.pocketvoice/files/sessions/`.

| Session | Settings | What you learn |
|---|---|---|
| G · A/B in noise | the same noise as session B, 20+ turns, alternate suppressors | WER per suppressor (paired by utterance) |
| H · A/B quiet | quiet room, 10+ turns | does either suppressor damage clean speech? |

Every turn writes `turnNNN_raw.wav`, `turnNNN_wiener.wav` and `turnNNN_neural.wav` — the *same* utterance through
both suppressors (rendered offline from the raw audio, so the comparison is fair even though the live turn used only
one). In the Speech Lab app, the **Android capstone → Capstone 2** tab compares WER and ASR time per `ns_type` and
plays the renders side by side. Check `perf.csv`: the neural path must still keep p99 frame time well under 10 ms.

**What to expect.** On held-out data (MS-SNSD test speakers and noise files not used in training) the network helps
most at low SNR and should leave nearly clean speech almost untouched; the Wiener path in this app is aggressive and
also costs quality at high SNR. Whether either one lowers Whisper's WER is the open question this capstone answers
(week 15 D5).

## 6. Stretch goals

* Replace the VAD with **Silero VAD** (ONNX) — keep the `Endpointer` and compare false triggers in noise.
* Add a KV-cached decoder (export `past_key_values`) and measure the ASR speed-up.
* Stream LLM tokens into TTS by sentence to cut time-to-first-audio.
* Swap Whisper for a streaming transducer (sherpa-onnx Zipformer) and compare final-result latency.
* Move capture to **Oboe/AAudio** (C++) and measure the input latency difference.

## Layout

```
app/src/main/java/com/raikar/pocketvoice/
  core/            pure Java, unit-tested: Fft, NoiseSuppressor (Wiener | neural), BandGains, GainPredictor, Vad,
                   Endpointer, WhisperLogMel, WhisperTokenizer, MiniJson, GreedyDecoder, RingBufferF, PerfStats,
                   TurnRecord, Wav
  OnnxGainPredictor  ONNX Runtime session for the neural suppressor (direct buffers, reused every frame)
  AudioCapture     AudioRecord thread (URGENT_AUDIO priority) → ring buffer; optional platform AEC/NS/AGC
  VoiceAgent       real-time DSP loop + turn pipeline + CSV logging
  WhisperAsr       ONNX Runtime encoder/decoder + core front-end/decoder
  MediaPipeLlm / RuleLlm / LlmEngine   LLM stage
  Speaker          Android TextToSpeech with first-audio callback
  MainActivity     UI
app/src/test/      JUnit tests for core/ (+ Hugging Face reference features, neural-NS reference vectors)
models/neural_ns/  trained suppressor: neural_ns.onnx, neural_ns.pt, report.json, README.md
tools/export_whisper_onnx.py, tools/train_neural_ns.py
```

Note: this project was written and its pure-Java core tested without an Android SDK; the Android layer was
compiled against API stubs. If the first Gradle sync or build reports an API mismatch, the message will point at a
single call site in `AudioCapture`, `WhisperAsr`, `MediaPipeLlm` or `Speaker`.
