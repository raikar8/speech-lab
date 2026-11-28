"""Registry and shared plotting helpers for the theory figures and the labs."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .. import signals as S

REGISTRY: dict = {}


def viz(key: str):
    def deco(fn):
        REGISTRY[key] = fn
        return fn
    return deco


def layout(fig: go.Figure, height: int = 300, **kw) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12),
                      **kw)
    return fig


def show(fig: go.Figure, height: int = 300, **kw) -> None:
    st.plotly_chart(layout(fig, height, **kw), width="stretch")


def play(x: np.ndarray, sr: int = S.SR, label: str | None = None, where=None) -> None:
    """Audio player. The signal is written as 16-bit WAV without loudness normalisation (unless it would clip),
    so relative loudness between players is preserved."""
    w = where or st
    if label:
        w.caption(label)
    w.audio(S.to_wav_bytes(np.asarray(x, float)), format="audio/wav")


def spec_fig(x: np.ndarray, sr: int = S.SR, n_fft: int = 512, hop: int = 128, win: str = "hann",
             title: str = "", fmax: float | None = None, floor: float = -80, colorscale: str = "Viridis",
             mask: np.ndarray | None = None) -> go.Figure:
    X = S.stft(x, n_fft, hop, win)
    Z = S.db(X)
    Z = np.maximum(Z, Z.max() + floor)
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    keep = f <= (fmax or sr / 2)
    t = np.arange(len(X)) * hop / sr
    fig = go.Figure(go.Heatmap(z=Z[:, keep].T, x=t, y=f[keep], colorscale=colorscale,
                               colorbar=dict(title="dB", thickness=10)))
    fig.update_layout(title=title, xaxis_title="time (s)", yaxis_title="frequency (Hz)")
    return fig


def heat(Z: np.ndarray, x=None, y=None, title: str = "", colorscale: str = "Viridis", xt: str = "", yt: str = "",
         zmin=None, zmax=None) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=Z, x=x, y=y, colorscale=colorscale, zmin=zmin, zmax=zmax,
                               colorbar=dict(thickness=10)))
    fig.update_layout(title=title, xaxis_title=xt, yaxis_title=yt)
    return fig


def wave_fig(x: np.ndarray, sr: int = S.SR, title: str = "", mask: np.ndarray | None = None,
             name: str = "signal", max_points: int = 8000) -> go.Figure:
    step = max(1, len(x) // max_points)
    t = np.arange(len(x))[::step] / sr
    fig = go.Figure(go.Scatter(x=t, y=x[::step], name=name, line=dict(width=1)))
    if mask is not None:
        m = mask[::step].astype(float) * (np.abs(x).max() or 1)
        fig.add_scatter(x=t, y=m, name="true speech", fill="tozeroy", line=dict(width=0),
                        fillcolor="rgba(0,160,80,0.15)")
    fig.update_layout(title=title, xaxis_title="time (s)", yaxis_title="amplitude")
    return fig


@lru_cache(maxsize=32)
def utterance(seconds: float = 3.0, seed: int = 0, f0: float = 120.0):
    """Cached synthetic utterance (x, mask, segments)."""
    return S.synth_utterance(seconds, seed=seed, f0=f0)


@lru_cache(maxsize=32)
def noise(kind: str, n: int, seed: int = 1):
    return S.noise(kind, n, seed=seed)


def k(name: str) -> str:
    """Widget key namespaced per figure (figures never share widget keys)."""
    return f"viz-{name}"


def audio_source(key: str, seconds: float = 3.0, seed: int = 0, allow_upload: bool = True):
    """Lab input picker: synthetic speech (with ground truth), your microphone, or a WAV file.
    Returns (x, mask_or_None, label)."""
    opts = ["Synthetic speech (known ground truth)", "Record your voice", "Upload a WAV file"]
    src = st.radio("Audio source", opts if allow_upload else opts[:1], horizontal=True, key=f"{key}-src")
    if src.startswith("Synthetic"):
        c1, c2 = st.columns(2)
        sd = c1.number_input("Utterance seed", 0, 999, seed, key=f"{key}-seed")
        f0 = c2.slider("Voice pitch (Hz)", 80, 260, 120, key=f"{key}-f0")
        x, mask, _ = utterance(seconds, int(sd), float(f0))
        return x, mask, "synthetic"
    if src.startswith("Record"):
        rec = st.audio_input("Record (a few seconds; allow microphone access)", key=f"{key}-rec")
        if rec is None:
            st.info("Record something above — using synthetic speech until then.")
            x, mask, _ = utterance(seconds, seed)
            return x, mask, "synthetic"
        x, _ = S.read_wav(rec.getvalue())
        return x / (np.abs(x).max() + 1e-9) * 0.9, None, "recording"
    up = st.file_uploader("WAV file (mono or stereo, any sample rate; first 20 s used)", type=["wav"], key=f"{key}-up")
    if up is None:
        st.info("Upload a WAV — using synthetic speech until then.")
        x, mask, _ = utterance(seconds, seed)
        return x, mask, "synthetic"
    x, _ = S.read_wav(up.getvalue())
    return x / (np.abs(x).max() + 1e-9) * 0.9, None, "upload"
