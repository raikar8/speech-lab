# Pocket Voice Agent — Speech Lab capstone (Android)

A fully on-device, real-time **cascaded voice agent** you build in Android Studio and test on your phone.

```
mic (AudioRecord 16 kHz, float) ─► lock-free ring buffer ─► 10 ms real-time DSP thread:
      own Wiener noise suppressor (week 13) ─► Sohn LR VAD (week 6) ─► hysteresis endpointer (week 7)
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
`llm_tokens`, settings, `transcript`, `reply`.

`perf.csv` — one row per second of the real-time thread: mean/p50/p99/max compute per 10 ms frame (µs), deadline
misses (> 10 ms), ring-buffer drops.

## 5. Stretch goals

* Replace the VAD with **Silero VAD** (ONNX) — keep the `Endpointer` and compare false triggers in noise.
* Add a KV-cached decoder (export `past_key_values`) and measure the ASR speed-up.
* Stream LLM tokens into TTS by sentence to cut time-to-first-audio.
* Swap Whisper for a streaming transducer (sherpa-onnx Zipformer) and compare final-result latency.
* Move capture to **Oboe/AAudio** (C++) and measure the input latency difference.

## Layout

```
app/src/main/java/com/raikar/pocketvoice/
  core/            pure Java, unit-tested: Fft, NoiseSuppressor, Vad, Endpointer, WhisperLogMel, WhisperTokenizer,
                   MiniJson, GreedyDecoder, RingBufferF, PerfStats, TurnRecord, Wav
  AudioCapture     AudioRecord thread (URGENT_AUDIO priority) → ring buffer; optional platform AEC/NS/AGC
  VoiceAgent       real-time DSP loop + turn pipeline + CSV logging
  WhisperAsr       ONNX Runtime encoder/decoder + core front-end/decoder
  MediaPipeLlm / RuleLlm / LlmEngine   LLM stage
  Speaker          Android TextToSpeech with first-audio callback
  MainActivity     UI
app/src/test/      JUnit tests for core/ (+ Hugging Face reference features)
tools/export_whisper_onnx.py
```

Note: this project was written and its pure-Java core tested without an Android SDK; the Android layer was
compiled against API stubs. If the first Gradle sync or build reports an API mismatch, the message will point at a
single call site in `AudioCapture`, `WhisperAsr`, `MediaPipeLlm` or `Speaker`.
