"""How each speech technology evolved: interactive timelines, then-vs-now pipelines, and the lesson of each era."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from speechprep.history import ERAS, LESSONS, MILESTONES, PIPELINES
from speechprep.ui import go_theory

st.title("How speech technology evolved")
st.markdown(
    "Every technology in this course is easiest to understand as a **sequence of fixes**: each era solved the main "
    "limitation of the one before and introduced a new one. Hover over a point for what changed; open the week to "
    "learn it properly. The last tab shows how all five lines converge into today's voice agents."
)
COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2"]
tabs = st.tabs(list(MILESTONES) + ["The big picture"])
for tab, tech in zip(tabs, MILESTONES):
    with tab:
        eras = ERAS[tech]
        ms = sorted(MILESTONES[tech])
        fig = go.Figure()
        for i, era in enumerate(eras):
            pts = [m for m in ms if m[2] == era]
            fig.add_scatter(x=[m[0] for m in pts], y=[era] * len(pts), mode="markers+text",
                            text=[m[1] for m in pts], textposition="top center", name=era,
                            marker=dict(size=14, color=COLORS[i % len(COLORS)]),
                            hovertext=[f"<b>{m[1]}</b> ({m[0]})<br>{m[3]}<br><i>Week {m[4]}</i>" for m in pts],
                            hoverinfo="text")
        fig.update_layout(height=120 + 75 * len(eras), showlegend=False, margin=dict(l=10, r=10, t=20, b=10),
                          xaxis=dict(title="year", range=[min(m[0] for m in ms) - 3, 2027.5]),
                          yaxis=dict(categoryorder="array", categoryarray=eras))
        st.plotly_chart(fig, width="stretch", key=f"evo-{tech}")
        st.info(LESSONS[tech])
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Then**")
            st.graphviz_chart(PIPELINES[tech][0], width="stretch")
        with c2:
            st.markdown("**Now (2026)**")
            st.graphviz_chart(PIPELINES[tech][1], width="stretch")
        df = pd.DataFrame(ms, columns=["Year", "Milestone", "Era", "What changed", "Week"])
        st.dataframe(df, hide_index=True, width="stretch")
        weeks = sorted({m[4] for m in ms})
        pick = st.selectbox("Open the theory for week", weeks, key=f"evo-wk-{tech}")
        if st.button("Open", key=f"evo-go-{tech}", icon=":material/menu_book:"):
            go_theory(pick)

with tabs[-1]:
    st.markdown("**From five separate technologies to one voice agent.** Solid arrows: components a 2026 cascaded agent "
                "uses; dashed: what end-to-end speech LLMs absorb.")
    st.graphviz_chart("""digraph G { rankdir=LR; compound=true; node [shape=box, style="rounded,filled", fontname="Helvetica"];
subgraph cluster_front { label="front-end (weeks 11–14)"; style=dashed; aec [label="AEC", fillcolor="#e8f7e8"]; bf [label="beamforming", fillcolor="#e8f7e8"]; ns [label="noise suppression", fillcolor="#e8f7e8"]; }
vad [label="VAD + end-of-turn\\n(weeks 4–5)", fillcolor="#ffe9c7"]; asr [label="ASR\\n(weeks 6–10)", fillcolor="#eef5ff"];
llm [label="LLM\\n(text)", fillcolor="#f2f2f2"]; tts [label="TTS\\n(week 15)", fillcolor="#f6dcf6"]; codec [label="neural codec\\n(week 16)", fillcolor="#f6dcf6"];
s2s [label="speech LLM\\n(weeks 17–18)", fillcolor="#ffd6d6"];
aec -> bf -> ns -> vad -> asr -> llm -> tts; codec -> tts [style=dotted, label="tokens"];
ns -> s2s [style=dashed]; s2s -> codec [style=dashed]; asr -> s2s [style=dashed, label="encoder"]; llm -> s2s [style=dashed, label="backbone"]; }""",
                      width="stretch")
    rows = []
    for tech, ms in MILESTONES.items():
        for y, name, era, what, wk in ms:
            rows.append({"year": y, "technology": tech, "milestone": name})
    df = pd.DataFrame(rows)
    fig = go.Figure()
    for i, tech in enumerate(MILESTONES):
        d = df[df.technology == tech]
        fig.add_scatter(x=d.year, y=[tech] * len(d), mode="markers", marker=dict(size=11, color=COLORS[i]),
                        text=d.milestone, hoverinfo="text+x", name=tech)
    fig.add_vrect(x0=2011.5, x1=2013, fillcolor="gray", opacity=0.1, annotation_text="deep learning arrives")
    fig.add_vrect(x0=2019.5, x1=2022.5, fillcolor="gray", opacity=0.1, annotation_text="SSL & web-scale")
    fig.add_vrect(x0=2023, x1=2027, fillcolor="gray", opacity=0.1, annotation_text="LLM era")
    st.plotly_chart(fig.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=30, b=10),
                                      xaxis_title="year"), width="stretch", key="evo-all")
    st.markdown(
        "- **~2012**: deep learning replaces GMMs in ASR; within a few years DNNs take over VAD, KWS and enhancement.\n"
        "- **2019–2022**: Conformers, SpecAugment, self-supervised learning and Whisper make recognition robust; neural "
        "codecs appear; separation passes ideal masks.\n"
        "- **2023–2026**: codec language models make TTS zero-shot; LLMs learn to listen and speak; full-duplex models "
        "and LLM-decoder ASR arrive — while real-time products still rely on careful DSP front-ends and streaming "
        "models.")
