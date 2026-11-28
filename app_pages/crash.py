"""Crash course in a week: the essentials of speech technology in seven days."""
import streamlit as st

from speechprep import content
from speechprep.ui import go_theory, lab_link, question_expander

st.title("Crash course in a week")
st.markdown("Interview or project starting soon? Seven days, ~2–3 hours each: the essential theory sections, the labs "
            "that build intuition fastest, and the ★ questions to answer out loud.")
PLAN = [
    ("Sound, spectrograms and speech", [(1, 3), (2, 2), (2, 4), (3, 1)], ["spectrogram", "source_filter"]),
    ("VAD and turn-taking", [(4, 3), (5, 2), (5, 3)], ["classic_vad", "turn_taking"]),
    ("ASR from HMMs to transducers", [(6, 2), (7, 2), (7, 4), (8, 5)], ["ctc", "streaming"]),
    ("Modern ASR: SSL, Whisper, LLM decoders", [(9, 1), (9, 2), (9, 5), (10, 5)], ["decoding"]),
    ("Speech enhancement", [(11, 3), (12, 4), (13, 3), (13, 4), (14, 3)], ["classic_se", "masks"]),
    ("TTS, codecs and audio LLMs", [(15, 4), (16, 4), (17, 2), (18, 2), (18, 4)], ["codec", "voice_agent"]),
    ("Real-time embedded", [(19, 2), (19, 3), (20, 2), (20, 5)], ["embedded_budget", "fixed_point"]),
]
weeks = content.weeks()
for i, (title, secs, labs) in enumerate(PLAN, 1):
    with st.expander(f"Day {i} · {title}", expanded=(i == 1)):
        st.markdown("**Read**")
        for wk, dy in secs:
            sec = next(s for s in weeks[wk].days if s.day == dy)
            c1, c2 = st.columns([0.8, 0.2], vertical_alignment="center")
            c1.markdown(f"W{wk} · D{dy} — {sec.title}")
            if c2.button("Open", key=f"crash-{i}-{wk}-{dy}", width="stretch"):
                go_theory(wk, dy)
        st.markdown("**Play**")
        for lab in labs:
            lab_link(lab)
        st.markdown("**Answer out loud (★)**")
        for wk in sorted({w for w, _ in secs}):
            for q in [q for q in weeks[wk].questions if q.core and q.day in {d for w, d in secs if w == wk}]:
                question_expander(q, f"crash{i}")
