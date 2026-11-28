import streamlit as st

from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(21, "Neural codec & RVQ",
          "A neural codec encodes audio into frames, **quantises** each frame with **residual vector quantisation** "
          "(a cascade of codebooks, each coding what the previous ones missed), and decodes back. Bitrate = frames/s "
          "× codebooks × log₂(codebook size). Audio LLMs need few tokens per second — hence 12.5 Hz codecs like Mimi.",
          [("Codebooks used / codebook size", "RVQ depth and width."),
           ("Frames per second / codebooks / size", "bitrate calculator for real codecs.")],
          ["Watch the error fall with each added codebook — diminishing returns.",
           "Compute Mimi's bitrate (12.5 Hz, 8 × 2048) and EnCodec at 6 kbps (75 Hz, 8 × 1024).",
           "How many tokens per second would an LLM see from EnCodec if every codebook were a token?"])

render("w21_rvq")
st.subheader("Real codecs and the bitrate calculator")
render("w21_codecs")
