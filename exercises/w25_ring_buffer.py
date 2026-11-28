"""
title: A single-producer single-consumer ring buffer for real-time audio
week: 25
day: 3
level: medium
time: 40
tags: python, real-time, streaming, embedded
core: yes

Implement `class RingBuffer(capacity)` backed by a **preallocated** NumPy float array (no per-call allocation of the
storage, no Python lists of samples). Use separate read and write counters that only ever increase (the classic
lock-free SPSC design: the producer only writes `write_pos`, the consumer only writes `read_pos`).

* `available()` — samples ready to read; `space()` — samples that can be written.
* `write(x)` — write as many samples of `x` as fit (overruns drop the excess); return the number written. Handle
  wrap-around.
* `read(n)` — return up to `n` samples (fewer if not available) as a new array, advancing the read position.
* `peek(n)` — like read without consuming.
* `dropped` — total samples dropped by writes that didn't fit (an overrun counter you'd log in production).
"""

import numpy as np

class RingBuffer:
    def __init__(self, capacity):
        raise NotImplementedError  # TODO: implement

    def available(self):
        raise NotImplementedError  # TODO: implement

    def space(self):
        raise NotImplementedError  # TODO: implement

    def write(self, x):
        raise NotImplementedError  # TODO: implement

    def peek(self, n):
        raise NotImplementedError  # TODO: implement

    def read(self, n):
        raise NotImplementedError  # TODO: implement
