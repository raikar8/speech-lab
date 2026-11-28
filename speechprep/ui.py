"""Shared Streamlit helpers."""
from __future__ import annotations

import re

import streamlit as st

from . import content, papers, progress
from .plan import LABS, Task

PAGES = {
    "today": "app_pages/today.py",
    "roadmap": "app_pages/roadmap.py",
    "review": "app_pages/review.py",
    "mock": "app_pages/mock.py",
    "errorlog": "app_pages/errorlog.py",
    "theory": "app_pages/theory.py",
    "exercises": "app_pages/exercises.py",
    "papers": "app_pages/papers.py",
    "glossary": "app_pages/glossary.py",
    "evolution": "app_pages/evolution.py",
    "embedded": "app_pages/embedded.py",
    "atlas": "app_pages/atlas.py",
    "frontier": "app_pages/frontier.py",
    "crash": "app_pages/crash.py",
    "compare": "app_pages/compare.py",
    "capstone": "app_pages/capstone.py",
    "design": "app_pages/design.py",
    "settings": "app_pages/settings.py",
}

KIND_ICON = {"theory": ":material/menu_book:", "exercise": ":material/code:", "quiz": ":material/quiz:",
             "lab": ":material/science:", "project": ":material/build:", "review": ":material/replay:",
             "mock": ":material/timer:", "note": ":material/edit_note:"}

_BLOCK = re.compile(r"```(math|dot|viz)[ \t]*([^\n]*)\n(.*?)```", re.S)


def md(text: str) -> None:
    """Render Markdown with three kinds of live fenced blocks:

    ```math   one LaTeX equation (st.latex)
    ```dot    a Graphviz diagram (st.graphviz_chart)
    ```viz key   an interactive figure from speechprep.figures (plots, audio players, widgets)
    """
    from . import figures  # local import: figures imports ui helpers

    pos = 0
    for m in _BLOCK.finditer(text):
        chunk = text[pos:m.start()].strip()
        if chunk:
            st.markdown(chunk)
        kind, arg, body = m.group(1), m.group(2).strip(), m.group(3)
        if kind == "math":
            st.latex(body.strip())
        elif kind == "dot":
            st.graphviz_chart(body.strip(), width="stretch")
            if arg:
                st.caption(arg)
        else:
            with st.container(border=True):
                figures.render(arg or body.strip())
        pos = m.end()
    rest = text[pos:].strip()
    if rest:
        st.markdown(rest)


def data() -> dict:
    if "progress" not in st.session_state:
        st.session_state.progress = progress.load()
    return st.session_state.progress


def go_theory(week: int, day: int | None = None) -> None:
    st.session_state.theory_week = week
    st.session_state.theory_day = day
    st.switch_page(PAGES["theory"])


def go_exercise(key: str) -> None:
    st.session_state.exercise_key = key
    st.switch_page(PAGES["exercises"])


def go_papers(section: str | None) -> None:
    """Open the Papers page filtered to one week ('W12')."""
    st.session_state.papers_section = section
    st.switch_page(PAGES["papers"])


def go_mock(week: int | None) -> None:
    st.session_state.mock_week = week
    st.switch_page(PAGES["mock"])


def task_row(t: Task, key_prefix: str = "") -> None:
    d = data()
    c1, c2, c3 = st.columns([0.07, 0.68, 0.25], vertical_alignment="center")
    done = c1.checkbox("done", value=progress.is_done(d, t.tid), key=f"{key_prefix}{t.tid}",
                       label_visibility="collapsed")
    if done != progress.is_done(d, t.tid):
        progress.set_done(d, t.tid, done)
    label = f"~~{t.title}~~" if done else t.title
    c2.markdown(f"{KIND_ICON.get(t.kind, '')} {label}  \n:gray[{t.minutes} min · week {t.week}, day {t.day}]")
    k = f"{key_prefix}go-{t.tid}"
    if t.kind in ("theory", "quiz", "project", "note"):
        if c3.button("Open", key=k, width="stretch"):
            go_theory(t.week, t.day if t.kind in ("theory", "quiz") else None)
    elif t.kind == "exercise":
        if c3.button("Open", key=k, width="stretch"):
            go_exercise(t.ref)
    elif t.kind == "lab":
        lab_link(t.ref, "Open lab", c3)
    elif t.kind == "review":
        c3.page_link(PAGES["review"], label="Review", icon=":material/replay:")
    elif t.kind == "mock":
        if c3.button("Start", key=k, width="stretch"):
            go_mock(t.week)


def question_expander(q: content.Question, prefix: str = "") -> None:
    star = " ★" if q.core else ""
    with st.expander(f"{q.text}{star}"):
        md(q.answer)
        if q.tags:
            st.caption("Tags: " + ", ".join(q.tags))


def lab_link(key: str, label: str | None = None, where=None) -> None:
    """Page link to a lab, if that lab page exists."""
    title, path, _ = LABS[key]
    if (content.ROOT / path).exists():
        (where or st).page_link(path, label=label or f"Lab: {title}", icon=":material/science:")
    else:
        (where or st).caption(f"Lab '{title}' coming soon")


def sources(titles: list[str], label: str = "Primary sources", where=None) -> None:
    """Expander listing reading-list papers by exact title (links come from content/reading.md)."""
    known = papers.by_title()
    titles = [t for t in titles if t in known]
    if not titles:
        return
    with (where or st).expander(f"{label} ({len(titles)})", icon=":material/article:"):
        st.markdown(papers.refs_markdown(titles))
        st.caption("Tick them off and write notes on the Papers page.")


def lab_intro(week: int, title: str, what: str, params: list[tuple[str, str]], watch: list[str]) -> None:
    """Standard lab header: a short theory recap, what every control means, and what to look for."""
    st.caption(f"Week {week} · Lab")
    st.title(title)
    with st.expander("Before you start — what this lab shows and what every control means", expanded=False,
                     icon=":material/school:"):
        st.markdown(what)
        if params:
            st.markdown("**Controls**")
            st.markdown("\n".join(f"- **{n}** — {d}" for n, d in params))
        if watch:
            st.markdown("**Things to try**")
            st.markdown("\n".join(f"{i}. {w}" for i, w in enumerate(watch, 1)))
        if st.button("Read the theory for this week", key=f"labtheory-{week}", icon=":material/menu_book:"):
            go_theory(week)
