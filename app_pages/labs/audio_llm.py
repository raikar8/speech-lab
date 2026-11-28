import streamlit as st

from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(23, "Audio-LLM token budget",
          "An audio LLM turns seconds of audio into encoder frames, downsamples them in an **adapter**, and feeds the "
          "resulting **audio tokens** to the LLM with the text prompt. Cost: **prefill** ≈ 2 × parameters × tokens "
          "FLOPs (compute-bound), **decode** ≈ all weights read per generated token (memory-bandwidth-bound).",
          [("Audio length / encoder / adapter", "how many tokens the LLM sees."),
           ("Parameters / bits / device", "the model and the hardware it runs on.")],
          ["Compare 30 s through a 50 Hz encoder with 4× pooling vs a 12.5 Hz encoder.",
           "Fit a 7 B model on a phone: what bit width do you need? How fast is decoding at 50 GB/s?",
           "Halve the audio tokens per second and see prefill time fall."])

render("w23_tokens")
st.subheader("Can my device run it?")
c1, c2, c3 = st.columns(3)
params = c1.number_input("LLM parameters (billions)", 0.1, 100.0, 7.0)
bits = c2.select_slider("Weight bits", [16, 8, 4], 4)
toks = c3.number_input("Prompt tokens (audio + text)", 10, 100000, 800)
c1, c2, c3 = st.columns(3)
tflops = c1.number_input("Sustained TFLOP/s (prefill)", 0.1, 1000.0, 5.0)
bw = c2.number_input("Memory bandwidth (GB/s)", 5.0, 3000.0, 50.0)
out = c3.number_input("Tokens to generate", 1, 2000, 60)
wbytes = params * 1e9 * bits / 8
prefill = 2 * params * 1e9 * toks / (tflops * 1e12)
per_tok = wbytes / (bw * 1e9)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Weights", f"{wbytes / 1e9:.1f} GB")
c2.metric("Prefill", f"{prefill * 1000:.0f} ms")
c3.metric("Decode", f"{per_tok * 1000:.0f} ms/token")
c4.metric("Answer done", f"{(prefill + out * per_tok):.1f} s")
st.caption("Back-of-envelope bounds (perfect utilisation); real phones reach a fraction of peak. Time to first "
           "token ≈ prefill + one decode step.")
