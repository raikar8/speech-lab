import numpy as np
import plotly.graph_objects as go
import streamlit as st

from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(5, "Endpointing & turn-taking",
          "A voice agent must decide when the user has **finished their turn**. Silence-timeout endpointing waits for "
          "N ms of VAD silence — but people pause *within* turns. An **end-of-turn (EOT) model** looks at prosody "
          "and words at each pause and predicts whether the turn is complete, so it can respond fast after real ends "
          "and wait through hesitations. This lab simulates many turns with realistic pause statistics.",
          [("Median / spread of mid-turn pauses", "how long people hesitate inside a turn (log-normal)."),
           ("Silence timeout", "the classic rule: end the turn after this much silence."),
           ("VAD offset delay", "how late the VAD notices speech stopped (hangover + smoothing)."),
           ("EOT accuracy", "probability that the end-of-turn model classifies a pause correctly."),
           ("EOT fast / max wait", "wait used when the model says 'complete' / the fallback when it says 'not yet'.")],
          ["With timeout only, find the setting that cuts off < 5% of turns. What's the response delay?",
           "Enable the EOT model at 90% accuracy: compare both numbers.",
           "Drop EOT accuracy to 70%: when is it worse than a plain timeout?",
           "Use the hysteresis figure below to see where 'VAD offset delay' comes from."])

c1, c2, c3 = st.columns(3)
med = c1.slider("Median mid-turn pause (ms)", 100, 1000, 350)
spread = c2.slider("Pause spread (log-σ)", 0.2, 1.2, 0.6)
pauses_per_turn = c3.slider("Mean pauses per turn", 0.0, 4.0, 1.5)
c1, c2 = st.columns(2)
timeout = c1.slider("Silence timeout (ms)", 100, 2000, 700, step=50)
vad_delay = c2.slider("VAD offset delay (ms)", 0, 400, 100)
use_eot = st.toggle("Add an end-of-turn model", value=True)
c1, c2, c3 = st.columns(3)
acc = c1.slider("EOT accuracy", 0.5, 0.99, 0.9, disabled=not use_eot)
fast = c2.slider("EOT fast wait (ms)", 0, 500, 150, disabled=not use_eot)
maxw = c3.slider("EOT max wait (ms)", 500, 3000, 2000, step=100, disabled=not use_eot)

rng = np.random.default_rng(0)
N = 3000


def simulate(timeout_ms, eot):
    cut = 0
    delays = []
    for _ in range(N):
        k = rng.poisson(pauses_per_turn)
        ps = rng.lognormal(np.log(med), spread, k)
        ended = False
        for p in ps:  # mid-turn pauses
            wait = (fast if rng.random() > acc else maxw) if eot else timeout_ms
            if p > wait + 0 * vad_delay:
                cut += 1
                ended = True
                break
        if not ended:  # the real end of turn
            wait = (fast if rng.random() < acc else maxw) if eot else timeout_ms
            delays.append(vad_delay + wait)
    return cut / N, np.array(delays)


cut, dl = simulate(timeout, use_eot)
c1, c2, c3 = st.columns(3)
c1.metric("Turns cut off mid-sentence", f"{cut:.1%}")
c2.metric("Median response delay", f"{np.median(dl):.0f} ms")
c3.metric("p90 response delay", f"{np.percentile(dl, 90):.0f} ms")
ts = np.arange(150, 2001, 100)
pts = [simulate(t, False) for t in ts]
fig = go.Figure()
fig.add_scatter(x=[np.median(d) for _, d in pts], y=[c * 100 for c, _ in pts], mode="lines+markers",
                text=[f"timeout {t} ms" for t in ts], name="silence timeout sweep")
if use_eot:
    fig.add_scatter(x=[np.median(dl)], y=[cut * 100], mode="markers", marker=dict(size=14, symbol="star"),
                    name="with EOT model")
fig.add_vline(x=200, line_dash="dot", annotation_text="human ~200 ms")
st.plotly_chart(fig.update_layout(height=340, xaxis_title="median response delay (ms)",
                                  yaxis_title="% turns cut off", margin=dict(l=10, r=10, t=30, b=10)), width="stretch")
st.caption("Simulation with illustrative pause statistics; the shape of the trade-off, not the exact numbers, is the "
           "lesson. Real systems combine VAD, an EOT model and ASR partials.")
st.subheader("Where VAD offset delay comes from")
render("w5_hysteresis")
