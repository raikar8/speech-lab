"""
title: Beamforming — steering vectors, delay-and-sum, MVDR and beam patterns
week: 12
day: 2
level: medium
time: 45
tags: numpy, arrays, beamforming
core: yes

Uniform linear array of `M` mics at positions `m·d` (m = 0..M−1) along the x-axis; far-field source at angle θ measured
from the array axis; speed of sound c = 343 m/s. Delay of mic m relative to mic 0: `τ_m = m·d·cos θ / c`.

* `steering_vector(f, theta_deg, M, d, c=343.0)` — `exp(−j·2π·f·τ_m)` for m = 0..M−1, shape (M,).
* `das_weights(f, theta_deg, M, d)` — `a / M`.
* `mvdr_weights(R, a)` — `R⁻¹a / (aᴴ R⁻¹ a)` (use `np.linalg.solve`).
* `response(w, f, theta_deg, M, d)` — beamformer output for a unit plane wave from θ: `wᴴ a(θ)` (complex scalar).
* `beam_pattern(w, f, angles_deg, M, d)` — `|response|` for each angle (array).
* `spatial_alias_freq(d, c=343.0)` — `c / (2d)`.
"""

import numpy as np

def steering_vector(f, theta_deg, M, d, c=343.0):
    raise NotImplementedError  # TODO: implement


def das_weights(f, theta_deg, M, d):
    raise NotImplementedError  # TODO: implement


def mvdr_weights(R, a):
    raise NotImplementedError  # TODO: implement


def response(w, f, theta_deg, M, d):
    raise NotImplementedError  # TODO: implement


def beam_pattern(w, f, angles_deg, M, d):
    raise NotImplementedError  # TODO: implement


def spatial_alias_freq(d, c=343.0):
    raise NotImplementedError  # TODO: implement
