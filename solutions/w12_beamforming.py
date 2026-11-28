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
    tau = np.arange(M) * d * np.cos(np.deg2rad(theta_deg)) / c
    return np.exp(-2j * np.pi * f * tau)


def das_weights(f, theta_deg, M, d):
    return steering_vector(f, theta_deg, M, d) / M


def mvdr_weights(R, a):
    x = np.linalg.solve(R, a)
    return x / (a.conj() @ x)


def response(w, f, theta_deg, M, d):
    return complex(w.conj() @ steering_vector(f, theta_deg, M, d))


def beam_pattern(w, f, angles_deg, M, d):
    return np.array([abs(response(w, f, a, M, d)) for a in angles_deg])


def spatial_alias_freq(d, c=343.0):
    return c / (2 * d)
