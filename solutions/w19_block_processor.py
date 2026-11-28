"""
title: A real-time block processor (arbitrary bursts in, fixed hops out, stateful FIR)
week: 19
day: 3
level: hard
time: 55
tags: numpy, real-time, streaming, testing
core: yes

Audio drivers deliver bursts of arbitrary size; algorithms want fixed hops. Implement:

* `class StreamingFIR(h)` — `process(block)` filters one block of any length with FIR taps `h`, keeping the last
  `len(h) − 1` input samples between calls, so that concatenating outputs over many calls equals
  `np.convolve(x, h)[:len(x)]` (i.e. `scipy.signal.lfilter(h, [1], x)`).
* `class BlockProcessor(hop, fn)` — `push(samples) -> np.ndarray`: buffer incoming samples; every time `hop` samples
  are available, call `fn(hop_block)` (which returns an array of length hop) and append its result to the output;
  return all output produced by this push (possibly empty). Leftover samples wait for the next push.
  `latency_samples` attribute = hop − 1 (the worst-case wait of a sample before it is processed, ignoring compute).
* `run_in_bursts(x, burst_sizes, proc)` — feed `x` to `proc.push` in consecutive bursts with the given sizes (cycling
  through the list), concatenate the outputs.

Tests check that bursts of random sizes give exactly the same result as offline filtering.
"""
import numpy as np


class StreamingFIR:
    def __init__(self, h):
        self.h = np.asarray(h, float)
        self.state = np.zeros(len(h) - 1)

    def process(self, block):
        x = np.r_[self.state, np.asarray(block, float)]
        y = np.convolve(x, self.h)[len(self.state):len(self.state) + len(block)]
        if len(self.state):
            self.state = x[-len(self.state):]
        return y


class BlockProcessor:
    def __init__(self, hop, fn):
        self.hop, self.fn = hop, fn
        self.pending = np.zeros(0)
        self.latency_samples = hop - 1

    def push(self, samples):
        self.pending = np.r_[self.pending, np.asarray(samples, float)]
        outs = []
        while len(self.pending) >= self.hop:
            outs.append(np.asarray(self.fn(self.pending[:self.hop])))
            self.pending = self.pending[self.hop:]
        return np.concatenate(outs) if outs else np.zeros(0)


def run_in_bursts(x, burst_sizes, proc):
    out, i, k = [], 0, 0
    while i < len(x):
        n = burst_sizes[k % len(burst_sizes)]
        out.append(proc.push(x[i:i + n]))
        i += n
        k += 1
    return np.concatenate(out) if out else np.zeros(0)
