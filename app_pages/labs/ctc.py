import numpy as np
import streamlit as st

from speechprep import dsp
from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(7, "CTC explorer",
          "CTC lets a network output one symbol (or **blank**) per frame and defines the transcript as the "
          "**collapse** of that path: merge repeats, then drop blanks. The loss sums the probability of *every* path "
          "that collapses to the target, computed with a forward algorithm over the blank-interleaved label "
          "sequence. Decoding is greedy (argmax per frame) or prefix beam search.",
          [("Frame path", "type any frame-level path with '-' as blank to see what it collapses to."),
           ("Target / frames", "count how many alignments are valid."),
           ("Confidence", "how peaky the made-up network outputs are in the trellis.")],
          ["Type 'h-ee-ll-ll-oo': why does 'll-ll' give two l's but 'llll' one?",
           "Count alignments of 'too' — repeated letters need a blank between them.",
           "Lower the confidence in the trellis: watch probability spread across paths and greedy decoding fail."])

path = st.text_input("Frame-level path ('-' is blank)", "--hh-e-ll-ll-oo--")
out, prev = [], None
for ch in path:
    if ch != prev and ch != "-":
        out.append(ch)
    prev = ch
st.markdown(f"Collapses to **{''.join(out) or '∅'}**")
t1, t2, t3 = st.tabs(["Valid alignments", "Forward trellis", "Greedy vs beam"])
with t1:
    render("w7_ctc_paths")
with t2:
    render("w7_ctc_trellis")
with t3:
    rng = np.random.default_rng(int(st.number_input("Random seed", 0, 99, 3)))
    vocab = ["-", "a", "b", "c"]
    T = st.slider("Frames", 4, 12, 6)
    logits = rng.normal(0, 1.2, (T, 4))
    lp = logits - dsp.logsumexp(logits, axis=1)[:, None]
    greedy = "".join(vocab[i] for i in dsp.ctc_greedy(lp))
    beams = dsp.ctc_prefix_beam(lp, beam=8)
    st.markdown(f"Greedy: **{greedy or '∅'}**")
    st.table({"prefix": ["".join(vocab[i] for i in p) or "∅" for p, _ in beams[:6]],
              "log p (sum over paths)": [f"{s:.2f}" for _, s in beams[:6]]})
    st.caption("When outputs are uncertain, the most probable *path* (greedy) isn't the most probable *label "
               "sequence*: beam search sums paths that collapse to the same prefix.")
