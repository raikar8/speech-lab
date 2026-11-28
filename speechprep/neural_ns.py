"""Second capstone: an RNNoise-style neural noise suppressor that runs on the phone next to the Wiener filter.

Everything here mirrors the Android core bit for bit where it matters:

* framing — 20 ms sqrt-Hann windows, 10 ms hop at 16 kHz, exactly like ``NoiseSuppressor.java`` (frame m covers
  samples [160·(m−1), 160·(m+1)) with zeros before the start);
* 24 triangular bands on 161 bins (corner bins in ``CORNERS``), used both to pool the power spectrum into band
  energies and to interpolate band gains back to bins (``BandGains.java``);
* features — normalised log band energies and their first difference (48 values per frame);
* the network — two GRU layers (96 units) and a sigmoid layer giving 24 band gains; it is streamed one frame at a time
  with an explicit hidden state, which is how it is exported to ONNX and run by ONNX Runtime on Android.

The torch import is lazy so the DSP parts (and the tests that compare them with Java) work without PyTorch.
"""
from __future__ import annotations

import numpy as np

SR, WIN, HOP = 16000, 320, 160
BINS = WIN // 2 + 1
CORNERS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 19, 22, 26, 30, 35, 40, 46, 53, 61, 70, 82, 96, 112, 134, 160]
NB = len(CORNERS)
N_FEAT = 2 * NB
HIDDEN = 96
LOG_OFFSET, LOG_SCALE = 1.0, 3.0   # feature = (log10(E + 1e-8) + LOG_OFFSET) / LOG_SCALE
EPS = 1e-8


def band_matrix() -> np.ndarray:
    """W (NB × BINS): band energy = W @ power, bin gain = W.T @ band_gain (every bin's weights sum to 1)."""
    W = np.zeros((NB, BINS))
    for i in range(NB - 1):
        a, b = CORNERS[i], CORNERS[i + 1]
        for j in range(a, b):
            frac = (j - a) / (b - a)
            W[i, j] += 1 - frac
            W[i + 1, j] += frac
    W[NB - 1, CORNERS[-1]] = 1.0
    return W


W_BANDS = band_matrix()


def window() -> np.ndarray:
    i = np.arange(WIN)
    return np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * i / WIN))


def frames_power(x: np.ndarray) -> np.ndarray:
    """Power spectra of all frames exactly as the streaming Java code computes them: (frames, BINS)."""
    x = np.asarray(x, np.float64)
    n = len(x) // HOP
    xp = np.r_[np.zeros(HOP), x[:n * HOP]]
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    X = np.fft.rfft(xp[idx] * window(), axis=1)
    return (X.real ** 2 + X.imag ** 2)


def features_from_power(P: np.ndarray) -> np.ndarray:
    """(frames, BINS) power → (frames, 2·NB) features: normalised log band energies and their deltas."""
    E = P @ W_BANDS.T
    f = (np.log10(E + EPS) + LOG_OFFSET) / LOG_SCALE
    d = np.diff(f, axis=0, prepend=f[:1] * 0)
    d[0] = f[0]            # first frame: delta relative to an all-zero previous feature, as in the streaming code
    return np.concatenate([f, d], axis=1).astype(np.float32)


def ideal_band_gains(clean: np.ndarray, noisy: np.ndarray) -> np.ndarray:
    """Training target: sqrt(E_clean / E_noisy) per band, clipped to [0, 1]."""
    Ec = frames_power(clean) @ W_BANDS.T
    En = frames_power(noisy) @ W_BANDS.T
    return np.clip(np.sqrt(Ec / (En + EPS)), 0.0, 1.0).astype(np.float32)


class StreamingRef:
    """Python twin of the Android ``NoiseSuppressor`` in NEURAL mode: one HOP in, one HOP out."""

    def __init__(self, g_min_db: float = -15.0):
        self.hist = np.zeros(WIN)
        self.ola = np.zeros(WIN)
        self.prev = np.zeros(NB)
        self.first = True
        self.w = window()
        self.g_min = 10 ** (g_min_db / 20)

    def analyse(self, block: np.ndarray):
        self.hist = np.r_[self.hist[HOP:], np.asarray(block, np.float64)]
        X = np.fft.rfft(self.hist * self.w)
        P = X.real ** 2 + X.imag ** 2
        f = (np.log10(W_BANDS @ P + EPS) + LOG_OFFSET) / LOG_SCALE
        d = f - self.prev
        self.prev = f
        return X, np.r_[f, d].astype(np.float32)

    def synthesise(self, X: np.ndarray, band_gains: np.ndarray) -> np.ndarray:
        g = np.maximum(W_BANDS.T @ np.asarray(band_gains, np.float64), self.g_min)
        y = np.fft.irfft(X * g, WIN) * self.w
        self.ola += y
        out = self.ola[:HOP].copy()
        self.ola = np.r_[self.ola[HOP:], np.zeros(HOP)]
        return out


# ------------------------------------------------------------------ model (lazy torch)
def make_model():
    import torch
    import torch.nn as nn

    class BandGainNet(nn.Module):
        """Linear(48→96)+tanh → 2-layer GRU(96) → Linear(96→24) → sigmoid: 118,776 parameters, so about 0.12 M
        multiply-accumulates per 10 ms frame (≈12 MMAC/s)."""

        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(N_FEAT, HIDDEN)
            self.gru = nn.GRU(HIDDEN, HIDDEN, num_layers=2, batch_first=True)
            self.out = nn.Linear(HIDDEN, NB)

        def forward(self, feats, h0=None):
            z = torch.tanh(self.inp(feats))
            y, h = self.gru(z, h0)
            return torch.sigmoid(self.out(y)), h

    return BandGainNet()


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def enhance_offline(model, x: np.ndarray, g_min_db: float = -15.0) -> np.ndarray:
    """Run the network over a whole file using the exact streaming framing (for evaluation and listening)."""
    import torch
    ref = StreamingRef(g_min_db)
    n = len(x) // HOP
    feats, specs = [], []
    for m in range(n):
        X, f = ref.analyse(x[m * HOP:(m + 1) * HOP])
        feats.append(f)
        specs.append(X)
    with torch.no_grad():
        g, _ = model(torch.from_numpy(np.stack(feats))[None])
    g = g[0].numpy()
    out = np.concatenate([ref.synthesise(X, gb) for X, gb in zip(specs, g)])
    return out
