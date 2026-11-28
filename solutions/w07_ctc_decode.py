"""
title: CTC greedy and prefix beam search decoding
week: 7
day: 5
level: hard
time: 60
tags: numpy, ctc, decoding, beam-search
core: yes

`log_probs` (T, V) log-softmax outputs, blank = 0.

* `greedy(log_probs, blank=0)` — argmax per frame, then collapse (merge repeats, drop blanks). Return a list of ints.
* `prefix_beam_search(log_probs, beam=8, blank=0)` — the standard CTC prefix beam search. Keep, for each prefix, two
  log-probabilities: ending in blank (`pb`) and ending in non-blank (`pnb`). At each frame, for every prefix and token c:
  * c == blank → contributes to the *same* prefix's `pb`: `logaddexp(pb, pnb) + lp[blank]`;
  * c == last symbol of the prefix → the *same* prefix's `pnb` gets `pnb + lp[c]` (repeat collapses) and the *extended*
    prefix gets `pb + lp[c]` (a blank separated them);
  * otherwise → the extended prefix gets `logaddexp(pb, pnb) + lp[c]`.
  Merge contributions with logaddexp, keep the `beam` prefixes with the highest `logaddexp(pb, pnb)`. Start from the
  empty prefix with `pb = 0, pnb = −inf`. Return a list of `(prefix_tuple, log_prob)` sorted best first.

For a beam large enough to hold every prefix, the score of a prefix equals the exact CTC probability of that label
sequence (tests check against brute force).
"""
import numpy as np


def greedy(log_probs, blank=0):
    out, prev = [], None
    for b in np.argmax(log_probs, axis=1):
        if b != prev and b != blank:
            out.append(int(b))
        prev = b
    return out


def prefix_beam_search(log_probs, beam=8, blank=0):
    beams = {(): (0.0, -np.inf)}
    V = log_probs.shape[1]
    for t in range(len(log_probs)):
        nxt = {}

        def add(p, b, nb):
            ob, onb = nxt.get(p, (-np.inf, -np.inf))
            nxt[p] = (np.logaddexp(ob, b), np.logaddexp(onb, nb))
        for pfx, (pb, pnb) in beams.items():
            add(pfx, np.logaddexp(pb, pnb) + log_probs[t, blank], -np.inf)
            for c in range(V):
                if c == blank:
                    continue
                lp = log_probs[t, c]
                if pfx and pfx[-1] == c:
                    add(pfx, -np.inf, pnb + lp)
                    add(pfx + (c,), -np.inf, pb + lp)
                else:
                    add(pfx + (c,), -np.inf, np.logaddexp(pb, pnb) + lp)
        beams = dict(sorted(nxt.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:beam])
    return [(p, float(np.logaddexp(*v))) for p, v in sorted(beams.items(), key=lambda kv: -np.logaddexp(*kv[1]))]
