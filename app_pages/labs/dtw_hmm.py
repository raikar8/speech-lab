import numpy as np
import streamlit as st

from speechprep import dsp
from speechprep import signals as S
from speechprep.figs.base import heat, show
from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(6, "DTW & HMM decoding",
          "**DTW** aligns two sequences spoken at different speeds by dynamic programming over a frame-distance "
          "matrix — the basis of 1970s template recognisers. An **HMM** explains frames with hidden states that "
          "persist (self-loops) and advance; **Viterbi** finds the most likely state path. Both are the same idea: "
          "find the best monotonic path through a grid.",
          [("Speed", "how much faster the second rendition is."),
           ("Self-loop probability", "HMM's prior on staying in a state — a duration model."),
           ("Your recordings", "record the same word twice (or two different words) and DTW them.")],
          ["Make the second vowel sequence 2× faster: the path becomes steep.",
           "Lower the self-loop probability to 0.5: Viterbi starts jumping states on noise.",
           "Record 'yes' twice and 'no' once: is DTW(yes, yes) < DTW(yes, no)?"])

t1, t2, t3 = st.tabs(["DTW on synthetic vowels", "Viterbi in an HMM", "DTW your own words"])
with t1:
    render("w6_dtw")
with t2:
    render("w6_viterbi")
with t3:
    c1, c2, c3 = st.columns(3)
    recs = [c.audio_input(f"Recording {i + 1}", key=f"dtwrec{i}") for i, c in enumerate((c1, c2, c3))]
    feats = []
    for r in recs:
        if r is not None:
            x, _ = S.read_wav(r.getvalue())
            e = 10 * np.log10(np.convolve(x ** 2, np.ones(400) / 400, "same") + 1e-10)
            act = np.where(e > e.max() - 35)[0]
            x = x[act.min():act.max()] if len(act) > 10 else x
            feats.append(S.mfcc(x)[:, 1:])
    if len(feats) >= 2:
        M = np.array([[dsp.dtw(a, b)[0] / (len(a) + len(b)) for b in feats] for a in feats])
        show(heat(M, x=[f"rec {i + 1}" for i in range(len(feats))], y=[f"rec {i + 1}" for i in range(len(feats))],
                  title="length-normalised DTW distance (lower = more similar)", colorscale="Blues"), 300)
    else:
        st.info("Record at least two clips.")
