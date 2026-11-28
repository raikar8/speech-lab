"""Live figures embedded in the theory pages with a ```viz <key>``` block.

Each figure is a small function registered with @viz("key"). It draws with Streamlit directly (plots, audio players,
sliders), so the reader can play with the idea right where it is explained. Figures live in speechprep/figs/*.
"""
from __future__ import annotations

import streamlit as st

from .figs.base import REGISTRY
from .figs import foundations, dsp, phonetics, vad, asr, enhancement, hearing, quality, coding, beyond, generation, llm, embedded  # noqa: F401,E501  (registers figures)


def render(key: str) -> None:
    fn = REGISTRY.get(key)
    if fn is None:
        st.warning(f"Figure '{key}' is missing.")
        return
    fn()


def keys() -> list[str]:
    return list(REGISTRY)
