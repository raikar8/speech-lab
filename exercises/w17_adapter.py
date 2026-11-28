"""
title: Audio-LLM adapter — frame stacking, projection and prompt splicing
week: 17
day: 2
level: medium
time: 40
tags: numpy, audio-llm, adapter
core: yes

* `stack_frames(x, k)` — encoder features `x` (T, d) → (ceil(T/k), k·d): pad T with zeros up to a multiple of k, then
  concatenate every k consecutive frames (row-major: frame t's features come before frame t+1's).
* `project(x, W1, b1, W2, b2)` — the 2-layer MLP adapter `gelu(x @ W1 + b1) @ W2 + b2` with the tanh approximation
  `gelu(z) = 0.5·z·(1 + tanh(√(2/π)·(z + 0.044715·z³)))`.
* `audio_token_count(seconds, enc_hz, k)` — `ceil(ceil(seconds·enc_hz) / k)`.
* `splice(text_ids, audio_embeds, embed_table, placeholder)` — `text_ids` is a list containing exactly one
  `placeholder` id; return the (L, D) sequence of input embeddings where each text id becomes `embed_table[id]` and
  the placeholder is replaced by all rows of `audio_embeds` (n_audio, D) in order, plus the index range
  `(start, end)` (end exclusive) occupied by the audio rows.
"""

import math

import numpy as np

def stack_frames(x, k):
    raise NotImplementedError  # TODO: implement


def project(x, W1, b1, W2, b2):
    raise NotImplementedError  # TODO: implement


def audio_token_count(seconds, enc_hz, k):
    raise NotImplementedError  # TODO: implement


def splice(text_ids, audio_embeds, embed_table, placeholder):
    raise NotImplementedError  # TODO: implement
