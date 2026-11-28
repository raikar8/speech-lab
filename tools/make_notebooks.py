"""Generate the real-model notebooks in notebooks/ (edit here, then run: python tools/make_notebooks.py).

Each notebook only loads a pretrained model and wraps it as a function; data mixing, ground truth, metrics and
confidence intervals come from speechprep.realmodels, which is unit-tested (tests/test_realmodels.py).
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

SETUP = '''import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
ROOT = Path(os.environ.get("SPEECHLAB_ROOT") or                         # the repository root
            (Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd())).resolve()
sys.path.insert(0, str(ROOT))
from speechprep import realmodels as R, signals as S
pd.set_option("display.precision", 3)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})'''

DATA = '''# Point these at your data (or set the environment variables). With nothing set, the notebook falls back to the
# course's synthetic speech and noise so that it always runs — but only real data gives meaningful numbers.
CLEAN_DIR = os.environ.get("SPEECHLAB_CLEAN_DIR")   # e.g. MS-SNSD/clean_test, or LibriSpeech/test-clean
NOISE_DIR = os.environ.get("SPEECHLAB_NOISE_DIR")   # e.g. MS-SNSD/noise_test  (noise types not used in training)
N_UTT = int(os.environ.get("SPEECHLAB_N_UTT", 40))
SNRS = (0, 5, 10, 20)
if CLEAN_DIR and NOISE_DIR:
    clean = R.load_wav_dir(CLEAN_DIR, N_UTT, min_s=2.0, seed=0)
    noises = R.load_wav_dir(NOISE_DIR, None, min_s=2.0, seed=0)
    source = f"{len(clean)} utterances from {Path(CLEAN_DIR).name}, {len(noises)} noises from {Path(NOISE_DIR).name}"
else:
    clean = [S.synth_utterance(4.0, seed=s)[0] for s in range(N_UTT)]
    noises = [S.noise(k, 16000 * 30, seed=i) for i, k in enumerate(["pink", "brown", "babble", "white"])]
    source = "SYNTHETIC fallback data — set SPEECHLAB_CLEAN_DIR / SPEECHLAB_NOISE_DIR for real results"
mixtures = R.make_mixtures(clean, noises, SNRS, seed=0)
print(source, "→", len(mixtures), "mixtures at SNRs", SNRS)'''


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def vad_nb():
    return [
        md("# Real models I — Silero VAD vs the classical detectors\n\n"
           "Weeks 6–7 built an energy detector and the Sohn statistical-model VAD. Here they race **Silero VAD** — a "
           "small neural VAD widely used in production pipelines (including in front of Whisper) — on the *same* "
           "mixtures, scored on the *same* 10 ms grid against ground truth taken from the clean speech.\n\n"
           "**Install:** `pip install silero-vad soundfile matplotlib` — the model ships inside the pip package, "
           "so nothing else is downloaded.\n\n"
           "**What to look for:** AUC is threshold-free (how well the score *ranks* speech above non-speech); F1, "
           "miss and false-alarm rate are at one fixed threshold. A good VAD keeps its AUC as SNR falls, and "
           "the real-time factor tells you whether it fits an embedded budget (week 25)."),
        code(SETUP),
        code(DATA),
        md("## Wrap each detector as `audio → one score per 10 ms frame`\n\nSilero consumes 512-sample chunks "
           "(32 ms at 16 kHz) and keeps an internal recurrent state, exactly like the streaming loop of week 7: "
           "reset the state per file, then feed chunks in order."),
        code('''import torch
from silero_vad import load_silero_vad
torch.set_num_threads(1)                       # one core, as on a phone's audio thread
silero_model = load_silero_vad()               # bundled TorchScript model; load_silero_vad(onnx=True) for ONNX
CHUNK = 512

def silero(x):
    silero_model.reset_states()
    t = torch.from_numpy(np.asarray(x, np.float32))
    with torch.no_grad():
        p = [silero_model(t[i:i + CHUNK], R.SR).item() for i in range(0, len(t) - CHUNK + 1, CHUNK)]
    return R.to_frames(np.array(p), CHUNK, len(x) // R.HOP)

detectors = R.classical_detectors() | {"Silero VAD": silero}
x = mixtures[0].noisy
t0 = time.perf_counter(); silero(x); dt = time.perf_counter() - t0
print(f"Silero: {1e3 * dt / (len(x) / CHUNK):.2f} ms per 32 ms chunk on one thread "
      f"(RTF {dt / (len(x) / R.SR):.3f})")'''),
        md("## Score every detector on every mixture"),
        code('''table, curves = R.vad_benchmark(mixtures, detectors, threshold=0.5)
table.pivot(index="detector", columns="snr_db", values="auc").round(3)'''),
        code('''table.pivot(index="detector", columns="snr_db", values="f1").round(3)'''),
        code('''table.groupby("detector")[["miss", "false_alarm", "rtf"]].mean().round(4)'''),
        code('''fig, ax = plt.subplots(1, 2, figsize=(11, 4))
colour = {name: f"C{i}" for i, name in enumerate(detectors)}     # one colour per detector in every plot
for name in detectors:
    fa, hit, _ = curves[name]
    ax[0].plot(fa, hit, label=name, c=colour[name])
ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
ax[0].set(xlabel="false-alarm rate", ylabel="hit rate (1 − miss)", title="ROC, all SNRs pooled")
ax[0].legend()
for name in detectors:
    g = table[table.detector == name].sort_values("snr_db")
    ax[1].plot(g.snr_db, g.auc, "o-", label=name, c=colour[name])
ax[1].set(xlabel="SNR (dB)", ylabel="AUC", title="Robustness to noise")
plt.tight_layout()'''),
        md("## Look at one hard example\n\nThe lowest-SNR mixture: waveform, ground truth (from the clean "
           "speech) and each detector's score."),
        code('''m = next(m for m in mixtures if m.snr_db == min(SNRS))
truth = R.speech_truth(m.clean)
tt = np.arange(len(truth)) * R.HOP / R.SR
fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
ax[0].plot(np.arange(len(m.noisy)) / R.SR, m.noisy, lw=0.4, color="0.6", label="noisy")
ax[0].plot(np.arange(len(m.clean)) / R.SR, m.clean, lw=0.4, color="k", label="clean")
ax[0].legend(loc="upper right"); ax[0].set_title(f"{m.snr_db:.0f} dB SNR")
ax[1].fill_between(tt, 0, truth, color="0.85", label="truth", step="post")
for name, fn in detectors.items():
    s = fn(m.noisy); ax[1].plot(tt[:len(s)], s[:len(tt)], label=name, c=colour[name], lw=1)
ax[1].axhline(0.5, ls=":", c="k"); ax[1].set(xlabel="time (s)", ylabel="score"); ax[1].legend(loc="upper right")
plt.tight_layout()'''),
        md("## Questions\n\n1. At which SNR does each classical detector's AUC drop below 0.9? Why does the energy "
           "detector fail first on non-stationary noise (week 6 D3)?\n"
           "2. Silero's F1 at a 0.5 threshold vs its AUC: is the threshold well calibrated for these noises? Sweep "
           "`threshold` in `vad_benchmark` and pick one at a 5 % false-alarm budget.\n"
           "3. From the per-chunk time: what fraction of one phone core would Silero use, and how does that compare "
           "with the 10 ms Sohn VAD in the Android capstone's `perf.csv`?\n"
           "4. The ground truth closes gaps < 100 ms. How do the scores change if you do not (`R._close_gaps`)? "
           "What does that tell you about how VAD papers' numbers depend on labelling conventions?"),
    ]


def asr_nb():
    return [
        md("# Real models II — Whisper and wav2vec 2.0 on LibriSpeech, clean and noisy\n\n"
           "Weeks 9–11 explained CTC (wav2vec 2.0) and attention encoder–decoders (Whisper). This notebook measures "
           "them with the course's evaluation harness: one text normaliser for every system, corpus WER with a "
           "speaker-level bootstrap confidence interval, and paired comparisons (week 18).\n\n"
           "**Install:** `pip install transformers torch soundfile matplotlib`. Models download from the Hugging "
           "Face Hub on first use (whisper-tiny.en ≈ 150 MB, whisper-base.en ≈ 290 MB, wav2vec2-base-960h ≈ "
           "380 MB).\n\n"
           "**Data:** download *test-clean* from [OpenSLR 12](https://www.openslr.org/12) (346 MB), extract it, and "
           "set `LIBRI_DIR` to `…/LibriSpeech/test-clean`. Noise: [MS-SNSD](https://github.com/microsoft/MS-SNSD) "
           "`noise_test`.\n\n"
           "**The question this answers (week 15 D5):** does running a noise suppressor *before* the recogniser "
           "help or hurt WER?"),
        code(SETUP),
        code('''LIBRI_DIR = os.environ.get("SPEECHLAB_LIBRI_DIR")        # …/LibriSpeech/test-clean
NOISE_DIR = os.environ.get("SPEECHLAB_NOISE_DIR")        # …/MS-SNSD/noise_test
N_UTT = int(os.environ.get("SPEECHLAB_N_UTT", 100))      # 100 utterances ≈ 2,000 words; use all 2,620 for papers
SNR_DB = 5
assert LIBRI_DIR, "set SPEECHLAB_LIBRI_DIR (or LIBRI_DIR above) to an extracted LibriSpeech split"
items = R.librispeech_items(LIBRI_DIR, N_UTT, seed=0)
noises = R.load_wav_dir(NOISE_DIR, None, 2.0) if NOISE_DIR else [S.noise("babble", 16000 * 60, seed=1)]
rng = np.random.default_rng(0)
def noisy_copy(it, snr):
    mx = R.make_mixtures([it.audio], [noises[rng.integers(len(noises))]], (snr,), seed=int(rng.integers(1e9)),
                         pad_s=0.0)[0]
    return R.AsrItem(mx.noisy, it.ref, it.speaker, it.key)
noisy_items = [noisy_copy(it, SNR_DB) for it in items]
wiener = R.course_enhancers()["Wiener DD (week 13)"]
enh_items = [R.AsrItem(wiener(it.audio), it.ref, it.speaker, it.key) for it in noisy_items]
conditions = {"clean": items, f"noisy {SNR_DB} dB": noisy_items, f"noisy {SNR_DB} dB + Wiener": enh_items}
print(len(items), "utterances,", len({it.speaker for it in items}), "speakers,",
      sum(len(it.ref.split()) for it in items), "words")'''),
        md("## Wrap the models\n\n`transformers.pipeline` hides the feature extraction and decoding; each system "
           "becomes `audio → text`. Whisper writes punctuated, cased text and wav2vec 2.0 writes upper-case "
           "letters — the shared normaliser makes them comparable."),
        code('''import torch
from transformers import pipeline
device = 0 if torch.cuda.is_available() else -1
def hf_asr(name):
    p = pipeline("automatic-speech-recognition", model=name, device=device)
    return lambda x: p({"raw": np.asarray(x, np.float32), "sampling_rate": R.SR})["text"]
systems = {"whisper-tiny.en": hf_asr("openai/whisper-tiny.en"),
           "whisper-base.en": hf_asr("openai/whisper-base.en"),
           "wav2vec2-base-960h": hf_asr("facebook/wav2vec2-base-960h")}'''),
        code('''tables, results, hyps = [], {}, {}
for cond, its in conditions.items():
    t, res, h = R.asr_benchmark(its, systems)
    t.insert(0, "condition", cond)
    tables.append(t)
    results |= {f"{k} | {cond}": v for k, v in res.items()}
    hyps |= {f"{k} | {cond}": v for k, v in h.items()}
summary = pd.concat(tables, ignore_index=True)
summary'''),
        code('''fig, ax = plt.subplots(figsize=(9, 4))
w = 0.8 / len(systems)
for i, name in enumerate(systems):
    g = summary[summary.system == name]
    lo = [results[f"{name} | {c}"].ci[0] * 100 for c in g.condition]
    hi = [results[f"{name} | {c}"].ci[1] * 100 for c in g.condition]
    x = np.arange(len(g)) + i * w
    ax.bar(x, g["WER %"], w, label=name)
    ax.errorbar(x, g["WER %"], yerr=[g["WER %"] - lo, np.array(hi) - g["WER %"]], fmt="none", c="k", capsize=3)
ax.set_xticks(np.arange(len(conditions)) + w * (len(systems) - 1) / 2, list(conditions))
ax.set(ylabel="WER % (95 % CI, speaker bootstrap)"); ax.legend(); plt.tight_layout()'''),
        md("## Is the difference real? Paired bootstrap on the same utterances"),
        code('''pairs = [("whisper-tiny.en | clean", "whisper-base.en | clean"),
         (f"whisper-base.en | noisy {SNR_DB} dB", f"whisper-base.en | noisy {SNR_DB} dB + Wiener"),
         (f"wav2vec2-base-960h | noisy {SNR_DB} dB", f"wav2vec2-base-960h | noisy {SNR_DB} dB + Wiener")]
pd.DataFrame([{"a": a, "b": b} | R.compare_asr(results, a, b) for a, b in pairs])'''),
        md("## Where do the errors come from?\n\nThe utterances with the most errors for the strongest system "
           "in noise — read them: substitutions of rare words, deletions in low-SNR stretches, or insertions "
           "(Whisper hallucinations, week 22)?"),
        code('''key = f"whisper-base.en | noisy {SNR_DB} dB"
r = results[key]
worst = np.argsort(-r.per_utt_errors / np.maximum(r.per_utt_words, 1))[:8]
pd.DataFrame({"ref": [items[i].ref.lower() for i in worst], "hyp": [hyps[key][i] for i in worst],
              "errors": r.per_utt_errors[worst], "words": r.per_utt_words[worst]})'''),
        md("## Questions\n\n1. Whisper's published LibriSpeech test-clean WERs are in its paper (Radford et al. "
           "2022, Appendix D). How close is your subset, and is the paper inside your confidence interval?\n"
           "2. Does Wiener pre-processing help either recogniser? Explain the result with week 15 D5 (enhancement "
           "artefacts vs noise robustness learned in training — Iwamoto et al. 2022).\n"
           "3. wav2vec2-base-960h was fine-tuned on LibriSpeech only; Whisper was trained on 680 k hours of web "
           "audio. Which degrades faster in noise, and why?\n"
           "4. Measure RTF on your laptop CPU with `torch.set_num_threads(1)`. Which model could run in real time "
           "on the phone capstone?"),
    ]


def enh_nb():
    return [
        md("# Real models III — speech enhancement on held-out noise\n\n"
           "The classical suppressors of week 13, the **capstone's own neural suppressor** (if you trained it with "
           "`android/tools/train_neural_ns.py`) and any external model — for example **DeepFilterNet** — scored "
           "on the same mixtures with SI-SDR, STOI/ESTOI and log-spectral distance (week 18).\n\n"
           "**Install:** `pip install soundfile pystoi matplotlib` (`pesq` optional).\n\n"
           "**External models run in their own environment.** DeepFilterNet's pip package pins older numpy and "
           "needs torchaudio, so do not install it into the course environment. Instead this notebook writes the "
           "noisy mixtures to `notebooks/out/noisy/`; enhance that folder with any tool and point the notebook at "
           "the output folder. For DeepFilterNet, in a separate virtual environment (see its README for the "
           "versions it currently supports):\n\n"
           "```bash\npython -m venv ~/dfnet && source ~/dfnet/bin/activate\npip install deepfilternet\n"
           "deepFilter notebooks/out/noisy/*.wav --output-dir notebooks/out/enhanced_dfn\n```\n\n"
           "Files may come back at another sample rate (DeepFilterNet works at 48 kHz) and with a delay; the "
           "harness resamples to 16 kHz and aligns each output to the clean reference before scoring."),
        code(SETUP),
        code(DATA),
        code('''OUT_DIR = ROOT / "notebooks" / "out"
names = R.write_mixtures(mixtures, str(OUT_DIR))
print("wrote", len(names), "noisy files to", OUT_DIR / "noisy")'''),
        md("## Systems\n\nAdd any folder of enhanced files to `EXTERNAL` (name → folder)."),
        code('''systems = R.course_enhancers()
EXTERNAL = {"DeepFilterNet": OUT_DIR / "enhanced_dfn"}
for name, folder in EXTERNAL.items():
    if folder.exists() and any(folder.glob("*.wav")):
        systems[name] = R.folder_system(str(folder), mixtures)
    else:
        print(f"skipping {name}: no files in {folder} yet")
print("systems:", list(systems))'''),
        code('''table = R.enhancement_benchmark(mixtures, systems)
cols = [c for c in ["SI-SDR (dB)", "STOI", "ESTOI", "LSD (dB)", "PESQ-WB (withdrawn std)"] if c in table]
table.groupby("system")[cols + ["rtf"]].mean().sort_values("SI-SDR (dB)")'''),
        code('''fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for i, name in enumerate(["noisy (unprocessed)", *systems]):
    g = table[table.system == name].sort_values("snr_db")
    ax[0].plot(g.snr_db, g["SI-SDR (dB)"], "o-", label=name, c=f"C{i}")
    if "STOI" in g:
        ax[1].plot(g.snr_db, g["STOI"], "o-", label=name, c=f"C{i}")
ax[0].set(xlabel="input SNR (dB)", ylabel="SI-SDR (dB)"); ax[1].set(xlabel="input SNR (dB)", ylabel="STOI")
ax[0].legend(); plt.tight_layout()'''),
        md("## Listen\n\nObjective metrics disagree with ears more often than you would like (week 18). Listen to "
           "the same 0 dB mixture through every system."),
        code('''from IPython.display import Audio, display
m = next(m for m in mixtures if m.snr_db == 0)
for name, fn in ({"noisy": lambda x: x} | systems).items():
    y = R.align(m.clean, np.asarray(fn(m.noisy), float))[:6 * R.SR]          # first 6 s keeps the notebook small
    print(name); display(Audio(y, rate=R.SR))'''),
        md("## Questions\n\n1. Rank the systems by SI-SDR and by STOI. Do the rankings agree? Which metric "
           "would you trust for an ASR front end, and which for a hearing aid?\n"
           "2. Where does the capstone neural NS beat Wiener — low or high SNR? Relate it to what 24 band gains "
           "can and cannot remove (week 15 D2).\n"
           "3. These noise types were not in the capstone's training set (`noise_test` vs `noise_train`). Retrain "
           "with fewer noise files and measure the generalisation gap.\n"
           "4. Feed the enhanced folders to notebook 02 (ASR). Does the system with the best SI-SDR give the best "
           "WER?"),
    ]


def main():
    OUT.mkdir(exist_ok=True)
    for name, cells in [("01_silero_vad_vs_classical", vad_nb()), ("02_asr_whisper_wav2vec2", asr_nb()),
                        ("03_enhancement_benchmark", enh_nb())]:
        nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                     "language": "python"}})
        nbf.write(nb, OUT / f"{name}.ipynb")
        print("wrote", OUT / f"{name}.ipynb")


if __name__ == "__main__":
    main()
