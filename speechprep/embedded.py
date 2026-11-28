"""Planning tables for embedded speech (orders of magnitude, for teaching — benchmark the real hardware)."""

# target, example, compute, RAM, typical workloads
CHIPS = [
    ["Tiny MCU", "Cortex-M0+/M4 at 48–120 MHz", "10–100 MMAC/s (SIMD helps)", "64–512 KB",
     "energy VAD, small KWS, classical NS"],
    ["Capable MCU / DSP-MCU", "Cortex-M7/M55 + Ethos-U55 NPU", "0.1–100+ GMAC/s with NPU", "0.5–4 MB",
     "neural VAD, KWS, tiny SE"],
    ["Audio DSP", "HiFi 4/5, SHARC, C66x", "1–10 GMAC/s fixed point", "0.5–8 MB",
     "AEC, beamforming, NS, KWS in cars/hearables"],
    ["Phone CPU (big core)", "Cortex-A7xx/X-series", "~20–100 GFLOP/s per core (NEON)", "GBs (app limits ~1–4 GB)",
     "streaming ASR, SE, small LLMs"],
    ["Phone NPU", "Hexagon, Tensor TPU, APU", "~10–50+ TOPS int8 (peak)", "shares phone RAM",
     "LLMs, big encoders — if ops are supported"],
    ["Raspberry Pi 5 class", "4× Cortex-A76", "~50–100 GFLOP/s total", "4–8 GB", "Whisper small, Zipformer, TTS"],
]

# name, params (M), GMAC per second of audio (approx.), kind
MODELS = [
    ["Energy/WebRTC VAD", 0.001, 0.0001, "per 10 ms"],
    ["KWS DS-CNN (Hello Edge class)", 0.04, 0.003, "always-on"],
    ["RNNoise-class NS", 0.09, 0.02, "per 10 ms hop"],
    ["Silero-class VAD", 1.0, 0.05, "per 32 ms chunk"],
    ["DeepFilterNet-class NS", 2.0, 0.35, "48 kHz full-band"],
    ["Zipformer transducer (~70 M)", 70, 2.0, "streaming ASR"],
    ["Whisper tiny (39 M)", 39, 0.8, "per s for full 30 s windows; short clips padded to 30 s cost far more per s of speech"],
    ["Whisper small (244 M)", 244, 7.0, "per s for full 30 s windows"],
    ["1 B LLM decode (per token)", 1000, 1.0, "≈ 1 GMAC per generated token"],
]
