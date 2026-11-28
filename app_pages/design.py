"""System-design bank: open-ended speech system design problems with worked reference answers."""
import plotly.graph_objects as go
import streamlit as st

from speechprep import design as D
from speechprep.ui import go_theory

st.title("System-design bank")
st.markdown(
    "Open-ended design problems of the kind asked in speech/audio interviews and met in real projects. **Try each "
    "one first**: write down the questions you would ask, sketch the blocks, and add up a latency budget. Then open "
    "the reference answer. Budgets are design targets worked out from the frame sizes and stage costs taught in the "
    "course, not measurements of any product.")
with st.expander("A method that works for every problem"):
    st.markdown(
        "1. **Clarify**: who uses it, where (acoustics), on what hardware, offline or online, and what *success* "
        "means as a number.\n"
        "2. **Budget first**: latency (frame + look-ahead + compute + buffers), compute (MAC/s, % of a core), "
        "memory and power. Every later choice must fit.\n"
        "3. **Blocks**: capture → front end (AEC, beamforming, NS) → detection (VAD, wake word, endpointing) → "
        "recognition/understanding → output. Say which run per frame and which per utterance.\n"
        "4. **Trade-offs**: give two options per key block and say when you would pick each.\n"
        "5. **Failure modes and metrics**: how it breaks in the field and how you would measure it, per condition.\n"
        "6. **Iterate**: what you would measure first after a prototype, and the first thing you would change.")

names = {p.title: p.key for p in D.PROBLEMS}
choice = st.selectbox("Problem", list(names), key="design-problem")
p = D.BY_KEY[names[choice]]
st.subheader(p.title)
st.markdown(p.brief)
st.markdown("**Requirements**\n" + "\n".join(f"- {r}" for r in p.requirements))
st.text_area("Your design notes (kept for this session only)", key=f"design-notes-{p.key}", height=140)

if st.toggle("Show the reference answer", key=f"design-show-{p.key}"):
    a, b = st.columns(2)
    with a:
        st.markdown("**Questions to ask first**\n" + "\n".join(f"- {q}" for q in p.ask_first))
    with b:
        st.markdown("**Metrics**\n" + "\n".join(f"- {m}" for m in p.metrics))
    st.markdown("**Reference architecture**")
    st.graphviz_chart(D.graph(p), width="stretch")
    st.markdown("**Budget**")
    total = D.budget_total(p)
    fig = go.Figure()
    base = 0.0
    for stage, v in p.budget.items():
        fig.add_bar(y=[stage], x=[v], base=[base], orientation="h", name=stage, showlegend=False,
                    hovertemplate=f"{stage}: {v:g} {p.budget_unit}<extra></extra>")
        base += v
    if p.limit is not None:
        fig.add_vline(x=p.limit, line_dash="dash", annotation_text=f"requirement {p.limit:g} {p.budget_unit}")
    fig.update_layout(height=60 + 40 * len(p.budget), barmode="overlay", xaxis_title=p.budget_unit,
                      yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    st.markdown(f"Total **{total:g} {p.budget_unit}**"
                + (f" against a requirement of {p.limit:g} {p.budget_unit}." if p.limit is not None else ".")
                + f" {p.budget_note}")
    st.markdown("**Trade-offs**\n" + "\n".join(f"- {t}" for t in p.tradeoffs))
    st.markdown("**How it fails in the field**\n" + "\n".join(f"- {f}" for f in p.failures))
    if p.extensions:
        st.markdown("**Follow-up questions**\n" + "\n".join(f"- {e}" for e in p.extensions))
st.markdown("**Revise**")
cols = st.columns(len(p.weeks))
for c, w in zip(cols, p.weeks):
    if c.button(f"Week {w}", key=f"design-w{p.key}{w}"):
        go_theory(w)
