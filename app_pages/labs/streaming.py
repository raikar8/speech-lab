import streamlit as st

from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(10, "Streaming encoders",
          "A streaming encoder must emit outputs while audio arrives. Its **attention mask** decides what each frame "
          "may see: everything (offline), only the past (causal), or its **chunk** plus the past (chunked). The "
          "latency of a chunked encoder ≈ ((chunk−1)/2 + right-context) × frame period + compute. SpecAugment masks "
          "random time and frequency regions during training so models learn to use context.",
          [("Mask / chunk size / frame rate", "attention pattern and its look-ahead in ms."),
           ("Right context, compute", "extra future frames per chunk and time to process a chunk."),
           ("SpecAugment F, T", "max widths of frequency and time masks.")],
          ["Chunk 1 at 40 ms frames is causal: 0 ms look-ahead. Chunk 16 → up to 600 ms.",
           "Compute the latency of chunk 4 at 80 ms frames with 1 frame of right context and 20 ms compute.",
           "Push SpecAugment widths up until the speech is mostly hidden — that's too much."])

render("w8_masks")
st.subheader("Latency calculator")
c1, c2, c3, c4 = st.columns(4)
fr = c1.select_slider("Frame period (ms)", [10, 20, 40, 60, 80], 40)
ch = c2.slider("Chunk (frames)", 1, 32, 4)
rc = c3.slider("Right context (frames)", 0, 8, 0)
comp = c4.slider("Compute per chunk (ms)", 1, 200, 20)
avg = ((ch - 1) / 2 + rc) * fr + comp
worst = ((ch - 1) + rc) * fr + comp
st.metric("Average algorithmic + compute latency", f"{avg:.0f} ms", f"first frame of a chunk waits {worst:.0f} ms",
          delta_color="off")
util = comp / (ch * fr)
(st.error if util >= 1 else st.success)(f"Processor load for this encoder: {util:.0%} of real time "
                                         + ("— cannot keep up." if util >= 1 else "."))
st.subheader("SpecAugment")
render("w8_specaugment")
