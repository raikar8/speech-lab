"""System-design bank: open-ended speech system design problems, the way they come up in interviews and in real
projects. Each problem has requirements, the questions a good designer asks first, a reference architecture, a
latency/compute budget with its arithmetic, the main trade-offs, failure modes, metrics, and the weeks to revise.

Budgets are *design targets* worked out from the frame sizes and stage costs taught in the course, not measurements
of any product. Published figures are only quoted where a source is given in the week's reading list.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Problem:
    key: str
    title: str
    brief: str
    requirements: list[str]
    ask_first: list[str]
    architecture: str                                  # graphviz body (nodes and edges only)
    budget: dict[str, float]                           # stage -> milliseconds (or the unit in budget_unit)
    budget_note: str
    tradeoffs: list[str]
    failures: list[str]
    metrics: list[str]
    weeks: list[int]
    budget_unit: str = "ms"
    limit: float | None = None                         # the requirement the budget must meet
    extensions: list[str] = field(default_factory=list)


PROBLEMS: list[Problem] = [
    Problem(
        key="car",
        title="In-car voice assistant with barge-in",
        brief="A voice assistant for a production car: driver and passengers, road/wind/HVAC noise, music playing, "
              "hands-free phone calls on the same microphones. The assistant must be interruptible while it speaks.",
        requirements=[
            "Wake word plus push-to-talk; barge-in while the assistant (or music) plays through the cabin speakers.",
            "Works from idle to motorway speed with the fan on; separate the driver from the passenger zone.",
            "Same capture chain feeds hands-free telephony, which is tested against ITU-T P.1100 (narrowband) / "
            "P.1110 (wideband) and, for super-wideband/fullband, P.1120.",
            "Response (end of user speech → first assistant audio) under ~1 s for common commands; offline fallback "
            "for vehicle functions when there is no network.",
            "Runs on the head-unit SoC alongside navigation and media; predictable CPU share, no audio dropouts.",
        ],
        ask_first=[
            "How many microphones, where (overhead console, A-pillar, seat belts), and are they matched/calibrated?",
            "Is the speaker reference signal available to the AEC with a stable delay, and is there non-linear "
            "distortion from the amplifier at high volume?",
            "One recogniser for telephony and assistant, or separate tunings? (Telephony wants natural speech for "
            "humans; ASR prefers less aggressive suppression — week 15 D5.)",
            "Which commands must work offline, and which go to the cloud LLM?",
            "Sampling rate of the chain (16 kHz for ASR vs 32/48 kHz for SWB/FB telephony)?",
        ],
        architecture="""mics [label="mic array\\n(2–4 per zone)", fillcolor="#f2f2f2"]; ref [label="speaker reference\\n(music, TTS, far-end)", fillcolor="#f2f2f2"];
aec [label="multichannel AEC\\n+ residual echo suppr.", fillcolor="#e8f7e8"]; bf [label="zone beamformer\\n(MVDR / fixed)", fillcolor="#e8f7e8"];
ns [label="noise suppression\\n(ASR tuning)", fillcolor="#e8f7e8"]; kws [label="wake word\\n(always on)", fillcolor="#ffe9c7"];
vad [label="VAD + endpointer", fillcolor="#ffe9c7"]; asr [label="streaming ASR\\n(on-device)", fillcolor="#eef5ff"];
nlu [label="on-device NLU\\n(vehicle intents)", fillcolor="#eef5ff"]; llm [label="cloud LLM\\n(open questions)", fillcolor="#eef5ff"];
tts [label="TTS → cabin\\nspeakers", fillcolor="#f6dcf6"]; tel [label="telephony NS\\n(P.1100/1110 tuning)", fillcolor="#e8f7e8"];
mics -> aec -> bf -> ns -> kws; ns -> vad -> asr -> nlu; asr -> llm; nlu -> tts; llm -> tts; ref -> aec [style=dashed]; tts -> ref [style=dashed]; bf -> tel;""",
        budget={"end-of-turn wait": 500, "ASR finalise": 120, "NLU / LLM first token": 250, "TTS first audio": 100,
                "audio output buffer": 30},
        budget_note="Endpointing dominates: a 500 ms trailing-silence timeout (week 7) is already half the budget. "
                    "Streaming ASR means only the final chunk is left to decode after the endpoint. Vehicle intents "
                    "skip the LLM entirely and come in far under budget.",
        limit=1000,
        tradeoffs=[
            "**Shared vs separate tunings**: aggressive NS helps telephony MOS but can raise ASR WER — run two "
            "post-filters from one AEC + beamformer.",
            "**Fixed vs adaptive beamformer**: fixed beams per seat are robust and cheap; MVDR adapts to noise but "
            "needs a good speech/noise mask and can cancel the talker if steering is wrong.",
            "**On-device vs cloud ASR**: on-device gives offline control and privacy; cloud gives better long-tail "
            "accuracy. Hybrid: on-device first pass, cloud for open questions.",
            "**Barge-in sensitivity**: a low threshold interrupts on residual echo; a high one ignores the driver. "
            "Gate barge-in on AEC convergence and on the zone that is talking.",
        ],
        failures=[
            "Residual echo of the assistant's own voice triggers barge-in or the wake word (self-interruption).",
            "AEC divergence after a reference-delay jump (Bluetooth audio route change) — needs delay tracking.",
            "Wind buffeting / window open: non-stationary low-frequency noise breaks noise estimates (week 13).",
            "Passenger speech accepted as a driver command (zone confusion).",
            "Thermal throttling in summer makes the DSP thread miss deadlines (week 25).",
        ],
        metrics=["wake-word FRR at a fixed false accepts per hour, per speed/fan condition",
                 "WER per condition (idle, 50, 100+ km/h, fan levels, music on)",
                 "barge-in detection rate and false-interrupt rate",
                 "telephony: P.1100/P.1110 send/receive tests, echo, double-talk, P.863 / P.835-style scores",
                 "p50/p95 response latency; DSP p99 frame time and deadline misses"],
        weeks=[7, 14, 15, 18, 25],
        extensions=["Add in-car communication (ICC) between front and rear rows — ITU-T P.1150 — and explain why its "
                    "loop gain and delay constraints are tighter than the assistant's.",
                    "eCall (P.1140): what changes when the call must work after a crash with damaged speakers?"],
    ),
    Problem(
        key="hearing",
        title="Hearing-aid noise reduction",
        brief="A behind-the-ear hearing aid that adds noise reduction for speech in restaurants. Two microphones per "
              "device, wireless link between the two ears, a battery that must last all day.",
        requirements=[
            "End-to-end acoustic delay small enough that the user does not hear the processed sound and the direct "
            "sound through the vent as an echo or comb filter.",
            "Power budget in the low milliwatts for the whole signal chain.",
            "Preserve the talker's level and spatial cues (interaural level/time differences).",
            "Works with the prescribed gain/compression (WDRC) and the feedback canceller.",
        ],
        ask_first=[
            "Open or closed fitting? (Tolerable delay differs — Stone et al. 2008 found roughly 5–6 ms acceptable "
            "for open fittings and ~9 ms for closed — week 17.)",
            "Is binaural processing allowed over the ear-to-ear link, and what is its bandwidth and latency?",
            "Fixed-point DSP or a small neural accelerator? How many MACs per second are available?",
            "Should NR be on all the time or only when the scene classifier detects speech in noise?",
        ],
        architecture="""m [label="2 mics", fillcolor="#f2f2f2"]; dir [label="differential\\ndirectional mic", fillcolor="#e8f7e8"];
fb [label="filterbank\\n(low-delay, ~16–32 bands)", fillcolor="#eef5ff"]; nr [label="NR gain per band\\n(Wiener / small RNN)", fillcolor="#e8f7e8"];
wdrc [label="WDRC\\n(prescription)", fillcolor="#ffe9c7"]; afc [label="feedback\\ncanceller", fillcolor="#ffe9c7"];
syn [label="synthesis", fillcolor="#eef5ff"]; rec [label="receiver", fillcolor="#f2f2f2"]; scene [label="scene\\nclassifier", fillcolor="#f6dcf6"];
m -> dir -> fb -> nr -> wdrc -> syn -> rec; rec -> afc [style=dashed]; afc -> fb [style=dashed]; scene -> nr [style=dashed]; scene -> dir [style=dashed];""",
        budget={"ADC + anti-alias": 0.5, "analysis filterbank": 2.0, "gain computation": 0.5,
                "synthesis": 1.5, "DAC + receiver": 0.5},
        budget_note="With a 5–6 ms target there is no room for a 20 ms STFT. Low-delay filterbanks (asymmetric "
                    "windows, week 3; or a short-window WOLA) and gains applied by a short filter are the standard "
                    "answer. Neural NR fits only if it runs on the band envelopes at a low frame rate.",
        limit=6,
        tradeoffs=[
            "**Frequency resolution vs delay**: fewer, wider bands → lower delay but coarser noise reduction.",
            "**Directionality vs naturalness**: strong beams improve SNR in front but remove awareness of sounds "
            "from the side and behind.",
            "**Binaural vs bilateral**: binaural beamforming gains more SNR but must preserve interaural cues and "
            "costs radio power.",
            "**NR strength vs listening effort**: aggressive suppression can lower comfort without improving "
            "intelligibility — measure both.",
        ],
        failures=["Comb filtering from the vent path when delay grows (week 17 D3).",
                  "Feedback whistle when NR or WDRC raises gain in quiet bands; the canceller must adapt fast enough.",
                  "Own-voice processed as noise; talker in a reverberant room suppressed.",
                  "Scene classifier toggling NR on and off (pumping)."],
        metrics=["SNR improvement and HASPI/HASQI-style measures on aided simulations",
                 "speech reception threshold in noise with listeners (adaptive test)",
                 "added stable gain from the feedback canceller", "end-to-end delay (measured, not computed)",
                 "current draw / battery hours"],
        weeks=[3, 13, 17, 18],
    ),
    Problem(
        key="kws",
        title="Wake word on a microcontroller",
        brief="A battery-powered smart device with a Cortex-M class MCU (a few hundred kilobytes of RAM, no OS) must "
              "detect one wake phrase and wake up the main processor.",
        requirements=["Always listening; average power low enough for months on a battery (or a small share of a "
                      "mains device's standby budget).",
                      "False accepts below about one per day of background audio (TV, conversation).",
                      "Detection within a few hundred milliseconds of the end of the phrase.",
                      "Model + feature buffers + audio ring fit in RAM with the rest of the firmware."],
        ask_first=["What is the false-accept budget in false accepts per hour, and on what background audio?",
                   "Can a hardware VAD / analogue front end gate the MCU so the network runs only when sound is present?",
                   "Is there a second-stage verifier on the main processor or in the cloud after wake-up?",
                   "Int8 only? Is there a DSP extension or NPU (CMSIS-NN, Ethos-U)?"],
        architecture="""mic [label="PDM mic", fillcolor="#f2f2f2"]; hvad [label="low-power\\nVAD gate", fillcolor="#ffe9c7"];
mfcc [label="log-mel / MFCC\\n(fixed point)", fillcolor="#eef5ff"]; nn [label="DS-CNN / small CRNN\\nint8, ~20–100 k params", fillcolor="#e8f7e8"];
post [label="posterior smoothing\\n+ threshold", fillcolor="#eef5ff"]; wake [label="wake main CPU\\n→ 2nd-stage verifier", fillcolor="#f6dcf6"];
mic -> hvad -> mfcc -> nn -> post -> wake;""",
        budget={"feature frame hop": 20, "network on 1 s window (per hop)": 5, "posterior smoothing window": 200,
                "wake-up signalling": 10},
        budget_note="Inference runs once per 20 ms hop over a ~1 s context; a small DS-CNN of the kind in "
                    "Zhang et al. 2017 (\"Hello Edge\") fits in tens of kilobytes and runs in real time on a "
                    "Cortex-M7; the 5 ms per hop here is a design allowance, not a measurement. Most of the detection delay is the smoothing window that keeps false accepts down.",
        limit=300,
        tradeoffs=["**Model size vs false accepts**: bigger models cut false accepts but cost RAM, power and wake-ups.",
                   "**Single vs two-stage**: a cheap first stage at high recall plus a strong verifier on the main "
                   "CPU gives a better overall operating point than one model at the edge.",
                   "**Threshold**: chosen on the DET curve at the false-accept budget, not at the EER."],
        failures=["The phrase spoken on TV triggers all devices in a neighbourhood (needs a verifier or audio "
                  "fingerprint).", "Children's and accented voices under-represented → high FRR (week 22).",
                  "Far-field and reverberation not in training data."],
        metrics=["false-reject rate at N false accepts per hour, on hours of real background audio",
                 "detection latency", "RAM/flash footprint", "average current"],
        weeks=[6, 7, 22, 25, 26],
    ),
    Problem(
        key="meeting",
        title="Meeting transcription with speaker labels",
        brief="Transcribe 1-hour meetings from a single conference-room device or a laptop recording, with who-said-"
              "what and timestamps, delivered a few minutes after the meeting (plus optional live captions).",
        requirements=["Speaker-attributed transcript; overlapping speech handled.", "Live captions with ~1–2 s delay "
                      "(optional); final transcript within minutes.", "Domain vocabulary (names, product terms).",
                      "Privacy: recordings may not leave the company's region."],
        ask_first=["Live captions or offline only? (Offline lets you use full-context models and two-pass decoding.)",
                   "How many speakers, how much overlap, and is speaker enrolment possible?",
                   "One far-field device (array?) or close-talk laptop mics per participant?",
                   "Is a word-level timestamp needed (for search/playback) or utterance-level?"],
        architecture="""a [label="recording\\n(array or mono)", fillcolor="#f2f2f2"]; fe [label="dereverb / beamform\\n(optional)", fillcolor="#e8f7e8"];
vad [label="VAD", fillcolor="#ffe9c7"]; dia [label="diarization\\n(segmentation + embeddings\\n+ clustering)", fillcolor="#ffe9c7"];
asr [label="ASR\\n(long-form, timestamps)", fillcolor="#eef5ff"]; al [label="align words\\nto speakers", fillcolor="#eef5ff"];
lm [label="LLM post-edit /\\nsummary (optional)", fillcolor="#f6dcf6"];
a -> fe -> vad -> dia -> al; vad -> asr -> al -> lm;""",
        budget={"VAD + diarization": 0.05, "ASR (large model, GPU)": 0.05, "alignment": 0.005, "LLM summary": 0.02},
        budget_unit="× real time",
        budget_note="Offline the metric is real-time factor, not latency: at ~0.1× real time a 1-hour meeting is "
                    "processed in ~6 minutes on one GPU. Live captions need a separate streaming ASR.",
        limit=0.2,
        tradeoffs=["**Diarize-then-recognise vs joint models**: the pipeline is modular and debuggable; joint "
                   "multi-talker ASR handles overlap better but is harder to train.",
                   "**Large offline model vs streaming**: big models are more accurate and hallucinate less with "
                   "good VAD; streaming is needed only for captions.",
                   "**LLM post-editing** fixes casing and names but can invent content — keep the raw transcript."],
        failures=["Overlapped speech: words attributed to the wrong person or dropped.",
                  "Whisper-style hallucination in long silences (Careless Whisper — week 22) → gate with VAD.",
                  "Speaker count wrong: one person split in two clusters after a mic move."],
        metrics=["WER and cpWER / speaker-attributed WER", "DER with and without overlap", "RTF and cost per hour",
                 "named-entity accuracy on a domain list"],
        weeks=[7, 11, 12, 16, 18, 22],
    ),
    Problem(
        key="callns",
        title="Noise suppression for video calls on laptops",
        brief="Real-time noise and reverberation suppression for a calling app on Windows/macOS laptops, from cheap "
              "to high-end CPUs, at 48 kHz.",
        requirements=["Added algorithmic delay well inside the call's mouth-to-ear budget (ITU-T G.114 recommends "
                      "≤ 150 ms one-way for most applications, and the network and jitter buffer use most of it).",
                      "A few percent of one CPU core on low-end laptops; no GPU assumed.",
                      "Removes keyboard clicks, fans, dogs; must not chop speech or music the user wants to share.",
                      "Quality measured with P.835-style SIG/BAK/OVRL ratings (P.808 crowdsourcing)."],
        ask_first=["Fullband (48 kHz) or wideband? Which codec follows (Opus at what bitrate)?",
                   "Is AEC handled by the OS or by us, and does NS run before or after it?",
                   "Must it preserve music (\"music mode\")?", "Personalised (target speaker) or generic?"],
        architecture="""mic [label="mic 48 kHz", fillcolor="#f2f2f2"]; aec [label="AEC", fillcolor="#e8f7e8"];
stft [label="20 ms window\\n10 ms hop", fillcolor="#eef5ff"]; dnn [label="small recurrent net\\n(ERB bands + deep filter)", fillcolor="#e8f7e8"];
post [label="gain floor /\\nsmoothing", fillcolor="#eef5ff"]; agc [label="AGC", fillcolor="#ffe9c7"]; enc [label="Opus encoder", fillcolor="#f6dcf6"];
mic -> aec -> stft -> dnn -> post -> agc -> enc;""",
        budget={"capture buffer": 10, "analysis window look-ahead": 10, "network look-ahead": 0,
                "OLA synthesis": 0, "encoder frame": 20},
        budget_note="The suppressor's own delay is one window minus one hop (~10 ms) plus any look-ahead frames; "
                    "DeepFilterNet-style models add ~2 frames of look-ahead for quality. The rest of the 150 ms "
                    "goes to the codec frame, network and jitter buffer.",
        limit=40,
        tradeoffs=["**Look-ahead vs quality**: each look-ahead frame adds 10 ms but helps onsets.",
                   "**Band gains vs deep filtering**: ERB-band gains are cheap but leave noise between harmonics; "
                   "deep filtering on low bins removes it at more compute.",
                   "**Suppression strength vs speech distortion**: optimise for OVRL, not just BAK."],
        failures=["Speech onsets clipped (\"first syllable missing\").", "Music or a laugh treated as noise.",
                  "CPU spikes on battery saver → dropouts; need a cheaper fallback mode.",
                  "Double suppression with the OS's built-in NS."],
        metrics=["P.835 SIG/BAK/OVRL (P.808 crowdsourcing) or a DNSMOS-style estimator for iteration",
                 "WER of the far-end ASR captions", "CPU % on the lowest supported laptop", "added delay (measured)"],
        weeks=[13, 15, 18, 19, 25],
    ),
    Problem(
        key="agent",
        title="On-device voice agent for a phone",
        brief="A private, offline voice assistant on an Android phone that answers general questions and controls "
              "the phone — the Pocket Voice Agent capstone, as a design problem.",
        requirements=["End of user speech → first audio under ~1 s.", "Everything on device; works in airplane mode.",
                      "Barge-in; works in a moving car and a café.", "Sustained use without overheating."],
        ask_first=["Which phones? (NPU availability decides the model sizes.)",
                   "Cascade (VAD → ASR → LLM → TTS) or a single speech-to-speech model? What quality bar?",
                   "How long are typical answers, and do they need tools (calendar, timers)?"],
        architecture="""mic [label="mic", fillcolor="#f2f2f2"]; ns [label="NS + AEC", fillcolor="#e8f7e8"]; vad [label="VAD +\\nendpointer", fillcolor="#ffe9c7"];
asr [label="Whisper-tiny/base\\nONNX int8", fillcolor="#eef5ff"]; llm [label="1–3B LLM\\nint4, NPU/GPU", fillcolor="#eef5ff"];
tts [label="streaming TTS", fillcolor="#f6dcf6"]; spk [label="speaker", fillcolor="#f2f2f2"];
mic -> ns -> vad -> asr -> llm -> tts -> spk;""",
        budget={"end-of-turn wait": 400, "ASR (whole utterance)": 250, "LLM prefill + first token": 250,
                "TTS first chunk": 100},
        budget_note="Whisper is not streaming, so its time is paid after the endpoint; a streaming transducer would "
                    "remove most of it. Published full-duplex speech LLMs reach ~160–200 ms (Moshi) but on server "
                    "GPUs — compare on the Cascaded vs end-to-end page.",
        limit=1000,
        tradeoffs=["**Cascade vs end-to-end**: the cascade is debuggable, swappable and runs today; E2E is faster and "
                   "keeps paralinguistics but is far heavier.", "**Semantic endpointing** cuts the wait but needs a "
                   "model that understands incomplete sentences.",
                   "**Speculative start**: begin LLM prefill on the partial transcript before the endpoint."],
        failures=["Thermal throttling after minutes of use.", "Assistant hears itself (AEC off on some devices).",
                  "LLM long answers → TTS queue grows; must stream and allow interruption."],
        metrics=["p50/p95 latency per stage (turns.csv)", "WER", "task success", "battery % per 10 minutes",
                 "DSP p99 frame time (perf.csv)"],
        weeks=[7, 11, 20, 23, 24, 25, 26],
    ),
    Problem(
        key="translate",
        title="Live speech translation for a conference",
        brief="Simultaneous English → German subtitles and synthetic speech for talks streamed to remote attendees.",
        requirements=["Subtitles a few seconds behind the speaker at most.", "Speech output in a natural voice; "
                      "optional voice preservation.", "Technical vocabulary from the talk slides."],
        ask_first=["Subtitles only, or speech too? (Speech adds TTS latency and timing constraints.)",
                   "Is the talk script or slides available in advance for vocabulary biasing?",
                   "Cascade (ASR → MT → TTS) or direct speech translation?"],
        architecture="""a [label="stage mic", fillcolor="#f2f2f2"]; asr [label="streaming ASR\\n(EN)", fillcolor="#eef5ff"];
seg [label="segmentation /\\nwait-k policy", fillcolor="#ffe9c7"]; mt [label="simultaneous MT\\n(DE)", fillcolor="#eef5ff"];
sub [label="subtitles", fillcolor="#f6dcf6"]; tts [label="TTS (DE)", fillcolor="#f6dcf6"];
a -> asr -> seg -> mt -> sub; mt -> tts;""",
        budget={"ASR partial stabilisation": 600, "wait-k read-ahead (k≈3 words)": 1200, "MT decode": 150,
                "subtitle display": 50},
        budget_note="German verb-final word order forces the translator to wait for content: the wait-k policy "
                    "(Ma et al. 2019, week 22) trades Average Lagging against quality. Measure AL in seconds, "
                    "not words.",
        limit=3000,
        tradeoffs=["**k (look-ahead)**: small k = low lag but more guessing and rewrites; large k = better quality.",
                   "**Re-translation vs incremental**: rewriting subtitles improves quality but flickers.",
                   "**Cascade vs direct**: cascades reuse strong ASR and MT; direct models avoid error propagation."],
        failures=["ASR error on a term → wrong translation everywhere.", "Flicker from unstable partials.",
                  "TTS falls behind a fast speaker."],
        metrics=["BLEU/COMET vs Average Lagging curve", "term accuracy", "subtitle flicker rate"],
        weeks=[10, 11, 20, 22],
    ),
    Problem(
        key="voiceauth",
        title="Voice authentication for a bank's phone line",
        brief="Let customers verify their identity by voice on telephone calls, resistant to replayed recordings "
              "and voice cloning.",
        requirements=["Low false accept for impostors and spoofs; acceptable false reject for customers.",
                      "Narrowband/wideband telephone audio through different codecs.",
                      "Decision within the first seconds of the call.", "Fallback to other factors."],
        ask_first=["Text-dependent (passphrase) or text-independent?", "What is the cost ratio of a false accept to a "
                   "false reject? (Sets the operating point — t-DCF style.)",
                   "Which spoofing attacks are in scope: replay, TTS, voice conversion, injection into VoIP?"],
        architecture="""a [label="call audio\\n(8/16 kHz, codec)", fillcolor="#f2f2f2"]; vad [label="VAD", fillcolor="#ffe9c7"];
asv [label="speaker verification\\n(embeddings + scoring)", fillcolor="#eef5ff"]; cm [label="spoofing\\ncountermeasure", fillcolor="#e8f7e8"];
wm [label="watermark detector\\n(for compliant TTS)", fillcolor="#e8f7e8"]; fuse [label="score fusion\\n+ risk engine", fillcolor="#f6dcf6"];
a -> vad -> asv -> fuse; vad -> cm -> fuse; vad -> wm -> fuse;""",
        budget={"collect speech": 3000, "embedding + scoring": 100, "countermeasure": 150, "fusion": 5},
        budget_note="The time is dominated by collecting enough net speech (a few seconds) for a reliable embedding.",
        limit=4000,
        tradeoffs=["**Threshold**: from the DET curve at the business cost ratio, per channel type.",
                   "**Generalisation**: countermeasures trained on known attacks fail on new TTS — ASVspoof 5 "
                   "(week 22) evaluates on unseen attacks for this reason.",
                   "**Watermarks** only catch generators that embed them; they complement, not replace, detection."],
        failures=["New voice-cloning model not in training data.", "Codec mismatch raises false rejects.",
                  "Replay through a high-quality loudspeaker."],
        metrics=["EER and min t-DCF on in-domain and unseen attacks", "FRR at the target FAR per channel",
                 "time to decision"],
        weeks=[12, 19, 21, 22],
    ),
    Problem(
        key="lowrate",
        title="Voice over a low-bitrate radio link",
        brief="Push-to-talk voice for field teams over a narrowband radio or satellite link with a few kilobits per "
              "second and bursty packet loss.",
        requirements=["Intelligible speech at ≤ 3 kbit/s.", "Robust to 10–20 % packet loss in bursts.",
                      "Runs on a low-power handheld."],
        ask_first=["Exact bit budget and packet size?", "Latency tolerance (push-to-talk tolerates more than a "
                   "duplex call)?", "Noisy environments (wind, vehicles) at the talker?"],
        architecture="""mic [label="mic", fillcolor="#f2f2f2"]; ns [label="NS", fillcolor="#e8f7e8"];
enc [label="parametric / neural codec\\n(Codec 2, Lyra-style)", fillcolor="#eef5ff"]; fec [label="redundancy /\\ninterleaving", fillcolor="#ffe9c7"];
ch [label="radio link", fillcolor="#f2f2f2"]; plc [label="PLC (week 19)", fillcolor="#e8f7e8"]; dec [label="decoder", fillcolor="#eef5ff"];
mic -> ns -> enc -> fec -> ch -> plc -> dec;""",
        budget={"codec frame + look-ahead": 40, "packetisation (several frames)": 80, "link": 250,
                "jitter buffer": 100, "decode + PLC": 20},
        budget_note="Packing several codec frames per packet saves header overhead but adds delay and makes each "
                    "loss bigger. Lyra v1 ran at 3 kbit/s with ~90 ms latency; Codec 2 covers 700–3200 bit/s.",
        limit=600,
        tradeoffs=["**Parametric vs neural codec**: neural codecs sound far better at the same rate but cost compute "
                   "and can produce wrong-but-natural phonemes under errors.",
                   "**Redundancy vs bitrate**: in-band redundancy (Opus DRED-style) spends bits on robustness.",
                   "**Pre-processing**: NS before a low-rate codec matters more than at high rates."],
        failures=["Burst loss longer than the PLC can bridge.", "Codec trained on clean speech breaks in wind noise.",
                  "Misintelligibility of numbers and call signs."],
        metrics=["intelligibility (DRT/MRT-style word tests)", "P.863 MOS-LQO where applicable",
                 "word accuracy on call signs", "battery life"],
        weeks=[13, 19, 21],
    ),
]

BY_KEY = {p.key: p for p in PROBLEMS}


def budget_total(p: Problem) -> float:
    return float(sum(p.budget.values()))


def graph(p: Problem) -> str:
    return ('digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica"]; '
            + p.architecture + " }")
