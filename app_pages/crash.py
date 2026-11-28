"""Crash course in a week: the essentials of speech technology in seven days."""
import streamlit as st

from speechprep import content
from speechprep.ui import go_theory, lab_link, question_expander

st.title("Crash course in a week")
st.markdown("Interview or project starting soon? Seven days, ~2–3 hours each: the essential theory sections, the labs "
            "that build intuition fastest, and the ★ questions to answer out loud.")
PLAN = [
    ("Sound, spectrograms and speech", [(1, 3), (2, 2), (2, 4), (4, 1)], ["spectrogram", "source_filter"]),
    ("VAD and turn-taking", [(6, 3), (7, 2), (7, 3)], ["classic_vad", "turn_taking"]),
    ("ASR from HMMs to transducers", [(8, 2), (9, 2), (9, 4), (10, 5)], ["ctc", "streaming"]),
    ("Modern ASR: SSL, Whisper, LLM decoders", [(11, 1), (11, 2), (11, 5), (12, 5)], ["decoding"]),
    ("Speech enhancement", [(13, 3), (14, 4), (15, 3), (15, 4), (16, 3)], ["classic_se", "masks"]),
    ("TTS, codecs and audio LLMs", [(20, 4), (21, 4), (23, 2), (24, 2), (24, 4)], ["codec", "voice_agent"]),
    ("Real-time embedded", [(25, 2), (25, 3), (26, 2), (26, 5)], ["embedded_budget", "fixed_point"]),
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
