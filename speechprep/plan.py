"""Turn the curriculum into a dated, day-by-day task list.

Every week has the same rhythm:
  Days 1-5  Theory section (with live figures) + coding exercise(s) + that day's questions
  Day 6     Lab day: the week's interactive lab (listen, tweak, watch) and a mini-project
  Day 7     Review day: spaced-repetition review + a timed self-test + a teach-back note
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from . import content

TOTAL_WEEKS = 26
DAY_NAMES = {1: "Theory + code", 2: "Theory + code", 3: "Theory + code", 4: "Theory + code",
             5: "Theory + code", 6: "Lab & project", 7: "Review & self-test"}

# lab key -> (title, page file, short description)
LABS = {
    "sampling": ("Sampling, aliasing & bit depth", "app_pages/labs/sampling.py",
                 "Build tones and chirps, sample them too slowly, and hear aliasing and quantisation noise."),
    "spectrogram": ("Spectrogram explorer", "app_pages/labs/spectrogram.py",
                    "Window length vs hop vs window type; linear, mel and MFCC views of your own voice."),
    "filters": ("Filter designer, resampler & adaptive filters", "app_pages/labs/filters.py",
                "Poles, zeros and group delay of real designs; polyphase resampling; an NLMS/RLS echo canceller."),
    "source_filter": ("Vowel synthesiser & rooms", "app_pages/labs/source_filter.py",
                      "Make vowels from a pitch pulse train and formant filters; add noise and reverberation."),
    "phonetics": ("Spectrogram-reading gym", "app_pages/labs/phonetics.py",
                  "Synthesise syllables, read their cues (bursts, VOT, formant transitions, frication) and test yourself."),
    "classic_vad": ("Classical VAD", "app_pages/labs/classic_vad.py",
                    "Energy, zero-crossing and Sohn's likelihood-ratio VAD against noise type and SNR."),
    "turn_taking": ("Endpointing & turn-taking", "app_pages/labs/turn_taking.py",
                    "Hysteresis, hangover and silence timeouts: the latency vs cut-off trade-off of voice agents."),
    "dtw_hmm": ("DTW & HMM decoding", "app_pages/labs/dtw_hmm.py",
                "Align two utterances spoken at different speeds; watch Viterbi pick a path through an HMM."),
    "ctc": ("CTC explorer", "app_pages/labs/ctc.py",
            "Blank symbols, alignment paths, the forward trellis, and greedy vs beam decoding."),
    "streaming": ("Streaming encoders", "app_pages/labs/streaming.py",
                  "Full vs chunked vs look-ahead attention masks, frame rates, latency and SpecAugment."),
    "decoding": ("Decoding with language models", "app_pages/labs/decoding.py",
                 "Beam search, LM fusion weight and contextual biasing on a toy recogniser."),
    "speaker": ("Speaker verification & diarization", "app_pages/labs/speaker.py",
                "Cosine scoring, EER and DET curves, and clustering a conversation into speakers."),
    "classic_se": ("Classical noise reduction", "app_pages/labs/classic_se.py",
                   "Spectral subtraction, Wiener and MMSE-STSA gains, musical noise, and listening tests."),
    "arrays_aec": ("Beamforming & echo cancellation", "app_pages/labs/arrays_aec.py",
                   "Beam patterns of microphone arrays, spatial aliasing, and an NLMS echo canceller."),
    "hearing_aid": ("Hearing-aid simulator", "app_pages/labs/hearing_aid.py",
                    "Simulate a hearing loss, fit gain and WDRC compression, and hear delay combing and feedback howl."),
    "quality_testing": ("Quality lab: metrics & listening tests", "app_pages/labs/quality_testing.py",
                        "Run a mini MOS/MUSHRA test, put confidence intervals on it, and compare with objective metrics."),
    "masks": ("Time-frequency masks", "app_pages/labs/masks.py",
              "Oracle IBM, IRM, PSM and complex masks: how good can masking get, and why phase matters."),
    "separation": ("Separation & generative enhancement", "app_pages/labs/separation.py",
                   "The permutation problem in separation, and why regression gives blurry answers."),
    "vocoder": ("Vocoders & phase", "app_pages/labs/vocoder.py",
                "Rebuild a waveform from a magnitude spectrogram with Griffin-Lim; durations and length regulation."),
    "speech_coding": ("Build a toy codec", "app_pages/labs/speech_coding.py",
                      "μ-law, ADPCM, an LPC vocoder and toy CELP; bitrate vs quality; packet loss and concealment."),
    "codec": ("Neural codec & RVQ", "app_pages/labs/codec.py",
              "Residual vector quantisation: codebooks, bitrate and distortion; token rates of real codecs."),
    "audio_llm": ("Audio-LLM token budget", "app_pages/labs/audio_llm.py",
                  "Seconds of audio → encoder frames → adapter → LLM tokens; context and cost of listening."),
    "spoof_watermark": ("Deepfake defence lab", "app_pages/labs/spoof_watermark.py",
                        "Embed and attack an audio watermark; score spoof detectors with EER and DET curves."),
    "voice_agent": ("Voice-agent latency", "app_pages/labs/voice_agent.py",
                    "Cascaded vs end-to-end vs full-duplex: a millisecond-by-millisecond latency waterfall."),
    "embedded_budget": ("Embedded budget calculator", "app_pages/labs/embedded_budget.py",
                        "Frame, look-ahead, compute and buffering latency; RAM, flash and MAC budgets on real chips."),
    "fixed_point": ("Fixed point & int8", "app_pages/labs/fixed_point.py",
                    "Q15 filters, int8 per-tensor vs per-channel weights, and what quantisation sounds like."),
}


@dataclass
class Task:
    tid: str
    kind: str  # theory | exercise | quiz | lab | project | review | mock | note
    title: str
    minutes: int
    week: int
    day: int
    ref: str = ""  # exercise key / lab key / etc.


def week_day_for(start: dt.date, date: dt.date) -> tuple[int, int] | None:
    idx = (date - start).days
    if idx < 0 or idx >= TOTAL_WEEKS * 7:
        return None
    return idx // 7 + 1, idx % 7 + 1


def date_for(start: dt.date, week: int, day: int) -> dt.date:
    return start + dt.timedelta(days=(week - 1) * 7 + day - 1)


def tasks_for(week: int, day: int) -> list[Task]:
    w = content.weeks().get(week)
    if w is None:
        return []
    out: list[Task] = []
    base = f"w{week:02d}d{day}"
    if day <= 5:
        sec = next((s for s in w.days if s.day == day), None)
        if sec:
            words = len(sec.body.split())
            out.append(Task(f"{base}-theory", "theory", f"Read: {sec.title}", max(25, words // 10), week, day))
        for ex in content.exercises_for(week, day):
            out.append(Task(f"{base}-ex-{ex.key}", "exercise", f"Code: {ex.title}", ex.minutes, week, day, ex.key))
        qs = [q for q in w.questions if q.day == day]
        if qs:
            out.append(Task(f"{base}-quiz", "quiz", f"Answer {len(qs)} questions out loud, then check",
                            5 * len(qs), week, day))
    elif day == 6:
        if w.lab and w.lab in LABS:
            out.append(Task(f"{base}-lab", "lab", f"Lab: {LABS[w.lab][0]}", 45, week, day, w.lab))
        if w.project:
            out.append(Task(f"{base}-project", "project", "Mini-project (see the week page)", 90, week, day))
    else:
        out.append(Task(f"{base}-review", "review", "Spaced-repetition review of all due cards", 30, week, day))
        out.append(Task(f"{base}-mock", "mock", f"Timed self-test: week {week} ({w.title})", 30, week, day))
        out.append(Task(f"{base}-note", "note", "Teach-back: explain this week to a friend in 5 points", 15,
                        week, day))
    return out


def all_tasks() -> list[Task]:
    return [t for wk in range(1, TOTAL_WEEKS + 1) for d in range(1, 8) for t in tasks_for(wk, d)]


def unlocked_questions(start: dt.date, today: dt.date):
    """Questions whose scheduled day has arrived (they join the review deck)."""
    return [q for q in content.all_questions() if date_for(start, q.week, q.day) <= today]
