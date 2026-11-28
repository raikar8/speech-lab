"""Speech Lab — a 26-week, day-by-day course in speech technology, from "what is sound?" to audio LLMs and
on-device deployment: VAD, ASR, speech enhancement, TTS, neural codecs, speech LLMs and embedded constraints.

Run from the repository root:
    streamlit run streamlit_app.py
"""
import streamlit as st

from speechprep.content import ROOT
from speechprep.plan import LABS
from speechprep.ui import PAGES

st.set_page_config(page_title="Speech Lab", page_icon=":material/graphic_eq:", layout="wide")


def page(key: str, title: str, icon: str, **kw):
    return st.Page(PAGES[key], title=title, icon=icon, **kw) if (ROOT / PAGES[key]).exists() else None


sections = {
    "Daily": [
        page("today", "Today", ":material/today:", default=True),
        page("roadmap", "Roadmap", ":material/map:"),
        page("review", "Review (spaced repetition)", ":material/replay:"),
        page("mock", "Self-test & mock interview", ":material/timer:"),
        page("errorlog", "Error log", ":material/bug_report:"),
    ],
    "Learn": [
        page("theory", "Theory by week", ":material/menu_book:"),
        page("exercises", "Coding exercises", ":material/code:"),
        page("papers", "Papers", ":material/article:"),
        page("glossary", "Glossary", ":material/dictionary:"),
    ],
    "Deep dives": [
        page("evolution", "How it evolved", ":material/timeline:"),
        page("compare", "Cascaded vs end-to-end", ":material/compare_arrows:"),
        page("embedded", "Embedded deployment guide", ":material/memory:"),
        page("atlas", "Model atlas", ":material/public:"),
        page("frontier", "Frontier watch (Nov 2026)", ":material/radar:"),
        page("design", "System-design bank", ":material/architecture:"),
    ],
    "Build": [
        page("capstone", "Android capstone", ":material/phone_android:"),
    ],
    "In a hurry?": [
        page("crash", "Crash course in a week", ":material/rocket_launch:"),
    ],
    "Labs": [st.Page(path, title=title, icon=":material/science:", url_path=f"lab_{key}")
             for key, (title, path, _) in LABS.items() if (ROOT / path).exists()],
    "Setup": [page("settings", "Settings & data", ":material/settings:")],
}
pages = {name: [p for p in ps if p is not None] for name, ps in sections.items()}
st.navigation({k: v for k, v in pages.items() if v}).run()
