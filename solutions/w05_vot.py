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
    x = np.asarray(x, float)
    n = 1 + (len(x) - frame) // hop if len(x) >= frame else 0
    return np.array([np.sum(x[i * hop:i * hop + frame] ** 2) for i in range(n)])


def burst_onset(x, sr, frame=80, hop=16, drop_db=20):
    e = short_time_energy(np.diff(np.asarray(x, float)), frame, hop)
    i = int(np.argmax(e >= e.max() * 10 ** (-drop_db / 10)))
    return i * hop / sr


def low_band_energy(x, sr, frame=400, hop=80, fmax=400):
    x = np.asarray(x, float)
    w = np.hanning(frame)
    f = np.fft.rfftfreq(frame, 1 / sr)
    keep = f <= fmax
    n = 1 + (len(x) - frame) // hop if len(x) >= frame else 0
    return np.array([np.sum(np.abs(np.fft.rfft(w * x[i * hop:i * hop + frame]))[keep] ** 2) for i in range(n)])


def voicing_onset(x, sr, start, frame=400, hop=80, drop_db=10, fmax=300):
    e = low_band_energy(x, sr, frame, hop, fmax)
    starts = np.arange(len(e)) * hop / sr
    centres = starts + frame / (2 * sr)
    ok = (starts >= start + 0.01) & (e >= e.max() * 10 ** (-drop_db / 10))
    return float(centres[np.argmax(ok)]) if ok.any() else len(x) / sr


def vot_ms(x, sr):
    b = burst_onset(x, sr)
    return 1000 * (voicing_onset(x, sr, b) - b)


def spectral_centroid(x, sr):
    x = np.asarray(x, float)
    P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float((f * P).sum() / P.sum())
