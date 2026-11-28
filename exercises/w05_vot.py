"""
title: Measure voice-onset time and fricative place from the waveform
week: 5
day: 2
level: medium
time: 45
tags: numpy, phonetics, vot, features
core: yes

Input is a single CV syllable at `sr` Hz that starts with silence (the stop closure).

* `short_time_energy(x, frame=80, hop=16)` — energy (sum of squares) of each frame of `frame` samples taken every `hop`
  samples (frames that do not fit are dropped). Return a 1-D array.
* `burst_onset(x, sr, frame=80, hop=16, drop_db=20)` — the release burst is a broadband click, so look at the
  **first difference** `d = np.diff(x)` (it boosts high frequencies and hides a low-frequency voice bar). Return the
  start time (s) of the first frame of `d` whose energy is within `drop_db` dB of the largest frame energy of `d`.
* `low_band_energy(x, sr, frame=400, hop=80, fmax=400)` — per frame: Hann-window it, take the rfft power and sum the bins
  with frequency ≤ `fmax`. Return the array (one value per frame that fits).
* `voicing_onset(x, sr, start, frame=400, hop=80, drop_db=10, fmax=300)` — voicing puts strong energy below 300 Hz
  (f0 and its first harmonics); aspiration noise does not. Consider only frames that **begin at least 10 ms after
  `start`** (so the burst itself is excluded). Return the **centre** time (frame start + frame/2, in seconds) of the first
  such frame whose low-band energy (`fmax`) is within `drop_db` dB of the maximum low-band energy over all frames.
* `vot_ms(x, sr)` — `1000 · (voicing_onset − burst_onset)`. (The frame-centre convention adds ~10 ms of bias; real
  phonetic tools refine the onset to the first glottal pulse.)
* `spectral_centroid(x, sr)` — `Σ f·P(f) / Σ P(f)` of the Hann-windowed power spectrum (rfft).
"""

import numpy as np

def short_time_energy(x, frame=80, hop=16):
    raise NotImplementedError  # TODO: implement


def burst_onset(x, sr, frame=80, hop=16, drop_db=20):
    raise NotImplementedError  # TODO: implement


def low_band_energy(x, sr, frame=400, hop=80, fmax=400):
    raise NotImplementedError  # TODO: implement


def voicing_onset(x, sr, start, frame=400, hop=80, drop_db=10, fmax=300):
    raise NotImplementedError  # TODO: implement


def vot_ms(x, sr):
    raise NotImplementedError  # TODO: implement


def spectral_centroid(x, sr):
    raise NotImplementedError  # TODO: implement
