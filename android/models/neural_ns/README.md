# Neural noise suppressor (capstone 2)

| File | What it is |
|---|---|
| `neural_ns.onnx` | the streaming model the app loads: inputs `features[1,1,48]`, `h_in[2,1,96]` → outputs `gains[1,1,24]`, `h_out[2,1,96]` (opset 17) |
| `neural_ns.pt` | PyTorch weights (`speechprep.neural_ns.make_model()`), used by the notebooks and for fine-tuning |
| `report.json` | held-out evaluation: SI-SDR and STOI of noisy / Wiener (Python port of the app's) / neural, overall and per input SNR |
| `train.log` | the training run |

Trained with `android/tools/train_neural_ns.py` (command in `report.json` → `data`). Validation uses MS-SNSD's
`clean_test` speakers and `noise_test` files, none of which were used in training. A fuller comparison (more mixtures,
STOI/ESTOI/LSD, the classical suppressors and external models such as DeepFilterNet) is in
`notebooks/03_enhancement_benchmark.ipynb`.

## Results on held-out data

SI-SDR (dB) on 40 mixtures of MS-SNSD `clean_test` speech with `noise_test` noise (from `report.json`):

| Input SNR | 0 dB | 5 dB | 10 dB | 20 dB | mean | STOI |
|---|---|---|---|---|---|---|
| unprocessed | 0.0 | 5.0 | 10.0 | 20.0 | 8.8 | 0.879 |
| the app's real-time Wiener (Python port) | 0.0 | 3.6 | 6.7 | 9.1 | 4.8 | 0.842 |
| **this model** (1,500 steps) | **1.9** | **6.0** | 9.8 | 13.0 | 7.7 | 0.871 |
| same recipe, 6,000 steps (not shipped) | 2.6 | 6.3 | 8.7 | 12.0 | 7.4 | 0.870 |

How to read it: the network improves noisy speech at 0–5 dB and beats the app's Wiener filter at every SNR, but above
~10 dB it still removes some speech, so the *unprocessed* signal scores higher there. The longer run traded
high-SNR quality for low-SNR gains, so the shorter one is shipped (most phone use is at 10–20 dB). Notebook 03
evaluates the same model against the course's *offline* Wiener and MMSE-STSA filters (512-point FFT, noise learned
from leading silence), which do better on these mixtures than the app's real-time, minimum-statistics Wiener path.
Your A/B sessions on the phone measure what matters most: WER and how it sounds in *your* noise.

**Known limitation — speech-domain mismatch.** MS-SNSD's `clean_train` is entirely VCTK: ~3 s read sentences with a
noise floor and few pauses. A first model trained on it hedged (gains ≈ 0.5 on clean speech from other corpora). The
trainer therefore joins clips with real pauses and level changes, includes nearly clean input (30–50 dB SNR) and adds
~10 % synthetic long-form speech. More varied clean speech (LibriSpeech, DNS Challenge) is the best next improvement.

## Data and licences

Trained on audio from the [Microsoft Scalable Noisy Speech Dataset (MS-SNSD)](https://github.com/microsoft/MS-SNSD)
(code: MIT License). Please cite: C. K. A. Reddy, E. Beyrami, J. Pool, R. Cutler, S. Srinivasan, J. Gehrke, "A
Scalable Noisy Speech Dataset and Online Subjective Test Framework", Proc. Interspeech 2019, pp. 1816–1820.

MS-SNSD lists these sources and licences for its audio:

* Edinburgh 56-speaker dataset (VCTK subset) — <https://datashare.is.ed.ac.uk/handle/10283/2791>, licence on that page
* PTDB-TUG, Graz University of Technology — Open Database License (ODbL) 1.0
* Freesound — CC0 files only
* DEMAND — CC BY-SA 3.0

The trained weights are provided for study. If you plan to use them in a product, check these licences (in particular
the share-alike terms of ODbL and CC BY-SA) yourself — this is not legal advice.
