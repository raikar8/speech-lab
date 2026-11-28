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
        raise NotImplementedError  # TODO: implement

    def process(self, block):
        raise NotImplementedError  # TODO: implement


class BlockProcessor:
    def __init__(self, hop, fn):
        raise NotImplementedError  # TODO: implement

    def push(self, samples):
        raise NotImplementedError  # TODO: implement


def run_in_bursts(x, burst_sizes, proc):
    raise NotImplementedError  # TODO: implement
