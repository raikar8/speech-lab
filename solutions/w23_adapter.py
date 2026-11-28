"""
title: Audio-LLM adapter — frame stacking, projection and prompt splicing
week: 23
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
    x = np.asarray(x, float)
    T, d = x.shape
    pad = (-T) % k
    x = np.r_[x, np.zeros((pad, d))]
    return x.reshape(-1, k * d)


def project(x, W1, b1, W2, b2):
    z = x @ W1 + b1
    g = 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))
    return g @ W2 + b2


def audio_token_count(seconds, enc_hz, k):
    return math.ceil(math.ceil(seconds * enc_hz) / k)


def splice(text_ids, audio_embeds, embed_table, placeholder):
    i = text_ids.index(placeholder)
    pre = embed_table[text_ids[:i]]
    post = embed_table[text_ids[i + 1:]]
    out = np.concatenate([pre, audio_embeds, post], axis=0)
    return out, (i, i + len(audio_embeds))
