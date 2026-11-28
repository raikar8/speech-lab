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
