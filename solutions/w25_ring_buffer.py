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
        self.buf = np.zeros(capacity)
        self.cap = capacity
        self.write_pos = 0
        self.read_pos = 0
        self.dropped = 0

    def available(self):
        return self.write_pos - self.read_pos

    def space(self):
        return self.cap - self.available()

    def write(self, x):
        x = np.asarray(x, float)
        n = min(len(x), self.space())
        self.dropped += len(x) - n
        i = self.write_pos % self.cap
        first = min(n, self.cap - i)
        self.buf[i:i + first] = x[:first]
        self.buf[:n - first] = x[first:n]
        self.write_pos += n
        return n

    def peek(self, n):
        n = min(n, self.available())
        i = self.read_pos % self.cap
        first = min(n, self.cap - i)
        return np.r_[self.buf[i:i + first], self.buf[:n - first]]

    def read(self, n):
        out = self.peek(n)
        self.read_pos += len(out)
        return out
