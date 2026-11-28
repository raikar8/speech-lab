import string
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

from speechprep import dsp
from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(11, "Decoding with language models",
          "A CTC model with no language model spells what it 'hears'. **Beam search** keeps the best prefixes; "
          "**shallow fusion** adds λ·log P_LM to every extension; **contextual biasing** adds a bonus while a "
          "hypothesis spells a phrase from a list (contacts, app names). Here the 'acoustic model' is simulated: "
          "per-frame letter posteriors with realistic confusions (d/t, e/i, m/n…).",
          [("Utterance", "what was actually said."),
           ("Acoustic confusion", "how often the acoustic model prefers a similar-sounding letter."),
           ("LM weight λ", "strength of a character bigram LM trained on a few voice commands."),
           ("Bias phrases / bonus", "words to boost and the log-score bonus per matching character."),
           ("Beam width", "number of prefixes kept.")],
          ["With λ = 0, raise confusion until greedy makes errors. Then raise λ.",
           "'call aditi now': the LM has never seen 'aditi', so it may 'correct' it to a common word. Add it to the bias list.",
           "Set the bias bonus very high and bias 'kitten': now it over-triggers — biasing has a cost."])

CORPUS = ["turn on the kitchen lights", "turn off the lights", "call mom now", "call the office", "play some music",
          "set a timer for ten minutes", "turn on the radio", "call dad", "what is the time", "open the door",
          "turn the music down", "send a message to mom", "the kitchen is warm", "lights on in the kitchen"]
VOCAB = ["-"] + list(string.ascii_lowercase) + [" "]
IDX = {c: i for i, c in enumerate(VOCAB)}
CONF = {"d": "t", "t": "d", "e": "i", "i": "e", "m": "n", "n": "m", "c": "k", "k": "c", "b": "p", "p": "b",
        "s": "z", "a": "e", "o": "u", "u": "o", "h": "n", "l": "r", "r": "l", "f": "v", "w": "v"}

c1, c2 = st.columns(2)
target = c1.selectbox("Utterance", ["turn on the kitchen lights", "call aditi now", "set a timer for ten minutes",
                                     "play some music"])
conf = c2.slider("Acoustic confusion", 0.0, 1.0, 0.45)
c1, c2, c3 = st.columns(3)
lam = c1.slider("LM weight λ", 0.0, 3.0, 1.0)
beam = c2.slider("Beam width", 1, 16, 8)
bonus = c3.slider("Bias bonus per char", 0.0, 4.0, 1.5)
bias = [w.strip() for w in st.text_input("Bias phrases (comma-separated)", "aditi").split(",") if w.strip()]

rng = np.random.default_rng(int(st.number_input("Noise seed", 0, 99, 1)))
frames = []
for ch in target:
    for _ in range(rng.integers(1, 3)):
        lg = rng.normal(0, 0.6, len(VOCAB))
        lg[IDX[ch]] += 4
        if ch in CONF and rng.random() < conf:
            lg[IDX[CONF[ch]]] += 4 + rng.uniform(0.2, 1.2)
        frames.append(lg)
    lg = rng.normal(0, 0.6, len(VOCAB)); lg[0] += 4; frames.append(lg)
L = np.array(frames)
lp = L - dsp.logsumexp(L, axis=1)[:, None]

big = Counter(); uni = Counter()
for s in CORPUS:
    s = "^" + s
    for a, b in zip(s, s[1:]):
        big[(a, b)] += 1; uni[a] += 1


def lm(prefix, c):
    prev = VOCAB[prefix[-1]] if prefix else "^"
    return float(np.log((big[(prev, VOCAB[c])] + 0.1) / (uni[prev] + 0.1 * len(VOCAB))))


def lm_bias(prefix, c):
    """Character LM + contextual biasing: a bonus for every character that keeps the current word on a bias phrase,
    and the accumulated bonus taken back if the word leaves the phrase (the 'failure arc' of a biasing WFST)."""
    word = "".join(VOCAB[i] for i in prefix).split(" ")[-1]
    ch = VOCAB[c]
    on_before = bool(word) and any(p.startswith(word) for p in bias)
    if ch == " ":
        b = 0.0 if (word in bias or not on_before) else -bonus * len(word)
    elif any(p.startswith(word + ch) for p in bias):
        b = bonus
    else:
        b = -bonus * len(word) if on_before else 0.0
    return lm(prefix, c) + b / max(lam, 1e-6)


def txt(p):
    return " ".join("".join(VOCAB[i] for i in p).split())


rows = []
g = txt(dsp.ctc_greedy(lp))
rows.append(["greedy (no LM)", g])
rows.append(["beam, no LM", txt(dsp.ctc_prefix_beam(lp, beam)[0][0])])
rows.append([f"beam + LM (λ={lam})", txt(dsp.ctc_prefix_beam(lp, beam, lm=lm, lm_weight=lam)[0][0])])
rows.append([f"beam + LM + bias {bias}", txt(dsp.ctc_prefix_beam(lp, beam, lm=lm_bias, lm_weight=max(lam, 1e-6))[0][0])])
df = pd.DataFrame(rows, columns=["decoder", "output"])
df["WER"] = [f"{dsp.wer(target, o):.0%}" for o in df.output]
st.dataframe(df, hide_index=True, width="stretch")
st.caption(f"Reference: **{target}** · {len(L)} frames. The LM knows only the command corpus in this lab's source.")
with st.expander("How the score is combined"):
    render("w6_wer")
