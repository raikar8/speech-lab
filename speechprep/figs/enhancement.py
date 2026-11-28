"""Figures (filled in below)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .. import signals as S
from .base import heat, k, noise, play, show, spec_fig, utterance, viz, wave_fig  # noqa: F401

from scipy import signal as sps

from .. import dsp


def _mix(snr, kind, seed=5, seconds=3.0):
    x, mask, _ = utterance(seconds, seed)
    y, n = S.mix_at_snr(x, noise(kind, len(x), seed + 3), snr, mask)
    return x, y, n, mask


@viz("w13_gains")
def w13_gains():
    st.markdown("**Suppression rules: gain applied to a bin vs that bin's SNR.**")
    xi_db = np.linspace(-25, 25, 200)
    xi = 10 ** (xi_db / 10)
    gamma = xi + 1  # typical observed a-posteriori SNR for that a-priori SNR
    fig = go.Figure()
    fig.add_scatter(x=xi_db, y=20 * np.log10(np.sqrt(np.maximum(1 - 1 / gamma, 1e-4))), name="power spectral subtraction")
    fig.add_scatter(x=xi_db, y=20 * np.log10(xi / (1 + xi)), name="Wiener ξ/(1+ξ)")
    fig.add_scatter(x=xi_db, y=20 * np.log10(dsp.mmse_stsa_gain(xi, gamma, 1e-4)), name="MMSE-STSA (Ephraim–Malah)")
    show(fig, 300, xaxis_title="a-priori SNR ξ (dB)", yaxis_title="gain (dB)", yaxis_range=[-30, 2])
    st.caption("All rules pass high-SNR bins unchanged and attenuate low-SNR bins; they differ in how hard they push "
               "at low SNR. Real systems also floor the gain (e.g. −15 to −25 dB) to avoid artefacts.")


@viz("w13_demo")
def w13_demo():
    c1, c2, c3 = st.columns(3)
    method = c1.radio("Method", ["subtraction", "wiener", "mmse"], horizontal=True, key=k("w11d-m"))
    snr = c2.slider("Input SNR (dB)", -5, 20, 5, key=k("w11d-s"))
    kind = c3.selectbox("Noise", S.NOISE_KINDS, index=1, key=k("w11d-n"))
    x, y, _, _ = _mix(snr, kind)
    y = np.r_[np.zeros(0), y]
    e = dsp.enhance(y, method)
    c1, c2 = st.columns(2)
    with c1:
        show(spec_fig(y, fmax=8000, title="noisy"), 240)
        play(y, label="noisy")
    with c2:
        show(spec_fig(e, fmax=8000, title=f"enhanced ({method})"), 240)
        play(e, label="enhanced")
    st.caption(f"SI-SDR {S.si_sdr(x, y):.1f} → {S.si_sdr(x, e):.1f} dB · segmental SNR {S.seg_snr(x, y):.1f} → "
               f"{S.seg_snr(x, e):.1f} dB. The noise estimate comes from the first 15 frames (a leading pause), so "
               "non-stationary noise (babble) is barely touched.")


@viz("w13_musical")
def w13_musical():
    over = st.slider("Over-subtraction factor α", 0.5, 4.0, 1.0, key=k("w11m-a"))
    floor = st.select_slider("Spectral floor β", [0.0, 0.01, 0.05, 0.1, 0.2], 0.0, key=k("w11m-f"))
    n = noise("white", S.SR * 2, 9) * 0.1
    N = S.stft(n)
    lam = np.mean(np.abs(N) ** 2, 0)
    G = dsp.spectral_subtraction(N, lam, over, max(floor, 1e-4))
    r = S.istft(G * N, length=len(n))
    show(spec_fig(r, fmax=8000, title="what's left of pure noise after spectral subtraction"), 240)
    play(r, label="residual — the isolated twinkling tones are 'musical noise'")
    st.caption("Random bins where the noise momentarily exceeds its average survive subtraction as short tones. Larger α "
               "kills more of them but distorts speech; a floor β leaves a smoother residual hiss that masks them.")


@viz("w13_noise_tracking")
def w13_noise_tracking():
    st.markdown("**Tracking the noise during speech (minimum statistics idea).** One frequency bin (~1 kHz).")
    win = st.slider("Minimum-search window (frames)", 10, 150, 80, key=k("w11t-w"))
    x, y, n, _ = _mix(5, "pink", seconds=5.0)
    t = np.arange(len(n)) / S.SR
    ramp = 1 + 1.5 * (t > 2.5)  # noise gets louder halfway
    y = x + n * ramp
    Y, Nn = S.stft(y), S.stft(n * ramp)
    b = 32
    P = np.abs(Y[:, b]) ** 2
    Ps = sps.lfilter([0.15], [1, -0.85], P)
    mn = np.array([Ps[max(0, i - win):i + 1].min() for i in range(len(Ps))]) * 1.5
    tf = np.arange(len(P)) * 128 / S.SR
    fig = go.Figure()
    fig.add_scatter(x=tf, y=10 * np.log10(P + 1e-12), name="noisy power", line=dict(width=1))
    fig.add_scatter(x=tf, y=10 * np.log10(np.abs(Nn[:, b]) ** 2 + 1e-12), name="true noise power", line=dict(width=1))
    fig.add_scatter(x=tf, y=10 * np.log10(mn + 1e-12), name="min-statistics estimate", line=dict(width=3))
    show(fig, 300, xaxis_title="time (s)", yaxis_title="dB")
    st.caption("The minimum of the smoothed power over the last ~1–2 s follows the noise floor even while speech is "
               "present, because speech doesn't occupy every bin all the time. Longer windows are steadier but react "
               "slower to the step at 2.5 s.")


@viz("w14_beam")
def w14_beam():
    c1, c2, c3, c4 = st.columns(4)
    m = c1.slider("Microphones", 2, 16, 4, key=k("w12b-m"))
    d = c2.slider("Spacing (cm)", 1.0, 20.0, 4.0, key=k("w12b-d")) / 100
    f = c3.slider("Frequency (Hz)", 200, 8000, 2000, step=100, key=k("w12b-f"))
    look = c4.slider("Steer to (°)", 0, 180, 90, key=k("w12b-l"))
    w = dsp.das_weights(f, look, m, d)
    ang, resp = dsp.beam_pattern(w, f, m, d)
    fig = go.Figure(go.Scatterpolar(r=np.maximum(20 * np.log10(resp + 1e-6), -40) + 40, theta=ang, mode="lines"))
    fig.update_layout(polar=dict(angularaxis=dict(direction="counterclockwise", rotation=0), sector=[0, 180],
                                 radialaxis=dict(range=[0, 42], tickvals=[0, 20, 40], ticktext=["−40", "−20", "0 dB"])))
    show(fig, 340, title="delay-and-sum beam pattern (linear array along 0°–180°)")
    alias = 343 / (2 * d)
    st.caption(f"Spatial aliasing begins above c/(2d) = {alias:.0f} Hz: extra 'grating lobes' appear. Aperture "
               f"{(m - 1) * d * 100:.0f} cm: at low frequencies the beam is wide no matter how you steer it.")


@viz("w14_mvdr")
def w14_mvdr():
    st.markdown("**MVDR vs delay-and-sum with an interferer.** Target at 90°, a loud interferer elsewhere.")
    c1, c2 = st.columns(2)
    inter = c1.slider("Interferer direction (°)", 0, 180, 40, key=k("w12m-i"))
    f = c2.slider("Frequency (Hz)", 300, 4000, 1500, step=100, key=k("w12m-f"))
    m, d = 6, 0.04
    a_t = dsp.steering_vector(f, np.array([90]), m, d)[0]
    a_i = dsp.steering_vector(f, np.array([inter]), m, d)[0]
    R = 100 * np.outer(a_i, a_i.conj()) + 0.1 * np.eye(m)
    fig = go.Figure()
    for name, w in [("delay-and-sum", dsp.das_weights(f, 90, m, d)), ("MVDR", dsp.mvdr_weights(R, a_t))]:
        ang, resp = dsp.beam_pattern(w, f, m, d)
        fig.add_scatter(x=ang, y=20 * np.log10(resp + 1e-6), name=name)
    fig.add_vline(x=inter, line_dash="dot", annotation_text="interferer")
    fig.add_vline(x=90, line_dash="dash", annotation_text="target")
    show(fig, 300, xaxis_title="direction (°)", yaxis_title="response (dB)", yaxis_range=[-60, 5])
    st.caption("MVDR keeps unit gain towards the target and places a deep null on the interferer, learned from the "
               "noise covariance. It needs an accurate target steering vector (or mask-based estimates) — errors make "
               "it cancel the target itself.")


@viz("w14_nlms")
def w14_nlms():
    st.markdown("**Echo cancellation with NLMS.** The far-end voice plays from the loudspeaker; the filter learns the "
                "echo path and subtracts it.")
    c1, c2, c3 = st.columns(3)
    mu = c1.slider("Step size μ", 0.01, 1.5, 0.5, key=k("w12n-mu"))
    dt = c2.toggle("Near-end talker (double-talk)", value=False, key=k("w12n-dt"))
    freeze = c3.toggle("Freeze adaptation during double-talk", value=False, key=k("w12n-fr"))
    sr = 8000
    far, _, _ = utterance(4.0, 31, 110)
    far = far[::2][:4 * sr]
    rng = np.random.default_rng(0)
    h = rng.normal(0, 1, 200) * np.exp(-np.arange(200) / 30)
    h[5] += 2
    echo = sps.lfilter(h / np.abs(h).sum() * 2, [1], far)
    near = np.zeros_like(far)
    flag = np.zeros(len(far), bool)
    if dt:
        nu, _, _ = utterance(2.0, 77, 200)
        near[int(1.5 * sr):int(1.5 * sr) + len(nu[::2])] = 0.8 * nu[::2][:len(far) - int(1.5 * sr)]
        flag = np.abs(near) > 0
    mic = echo + near + 0.003 * rng.normal(size=len(far))
    e, _ = dsp.nlms_aec(far, mic, 256, mu, freeze=flag if freeze else None)
    fr = 256
    erle = 10 * np.log10((S.frame_signal(echo, fr, fr) ** 2).sum(1) /
                         ((S.frame_signal(e - near, fr, fr) ** 2).sum(1) + 1e-9) + 1e-12)
    show(go.Figure(go.Scatter(x=np.arange(len(erle)) * fr / sr, y=erle)), 240, xaxis_title="time (s)",
         yaxis_title="ERLE (dB)", title="echo return loss enhancement (higher = more echo removed)")
    c1, c2 = st.columns(2)
    play(mic, sr, "microphone (echo + near-end)", c1)
    play(e, sr, "after AEC", c2)
    st.caption("Large μ converges fast but is noisy and diverges more easily; during double-talk the near-end voice "
               "corrupts adaptation unless a double-talk detector freezes it. Real AECs add a residual echo "
               "suppressor after the linear filter.")


@viz("w14_gcc")
def w14_gcc():
    st.markdown("**Where is the talker? GCC-PHAT time-difference of arrival between two mics.**")
    delay = st.slider("True delay (samples at 16 kHz)", -20, 20, 7, key=k("w12g-d"))
    rt = st.slider("Reverberation RT60 (s)", 0.0, 1.0, 0.3, key=k("w12g-r"))
    x, _, _ = utterance(2.0, 41)
    a = S.reverberate(x, rt, seed=1) + 0.01 * noise("white", len(x), 1)
    b = np.roll(S.reverberate(x, rt, seed=2), delay) + 0.01 * noise("white", len(x), 2)
    n = 2 * len(x)
    A, B = np.fft.rfft(a, n), np.fft.rfft(b, n)
    R = B * A.conj()
    cc_phat = np.fft.irfft(R / (np.abs(R) + 1e-12), n)
    cc_plain = np.fft.irfft(R, n)
    lags = np.r_[np.arange(0, 40), np.arange(-40, 0)]
    sel = np.r_[cc_phat[:40], cc_phat[-40:]]
    sel2 = np.r_[cc_plain[:40], cc_plain[-40:]]
    o = np.argsort(lags)
    fig = go.Figure()
    fig.add_scatter(x=lags[o], y=sel[o] / np.abs(sel).max(), name="GCC-PHAT")
    fig.add_scatter(x=lags[o], y=sel2[o] / np.abs(sel2).max(), name="plain cross-correlation", line=dict(dash="dot"))
    show(fig, 260, xaxis_title="lag (samples)", title=f"PHAT peak at {lags[o][np.argmax(sel[o])]} (true {delay})")
    st.caption("PHAT whitens the cross-spectrum so every frequency votes equally — sharp peaks even in reverberation. "
               "With mic spacing d, the delay gives the angle: cos θ = c·τ / d.")


@viz("w15_masks")
def w15_masks():
    c1, c2 = st.columns(2)
    snr = c1.slider("Input SNR (dB)", -10, 15, 0, key=k("w13m-s"))
    kind = c2.selectbox("Noise", S.NOISE_KINDS, index=3, key=k("w13m-n"))
    x, y, n, _ = _mix(snr, kind)
    X, N = S.stft(x), S.stft(n)
    Y = X + N
    masks = dsp.oracle_masks(X, N)
    pick = st.radio("Show mask", list(masks), horizontal=True, key=k("w13m-p"))
    M = masks[pick]
    show(heat(np.abs(M).T if pick == "cIRM" else M.T, y=np.fft.rfftfreq(512, 1 / S.SR),
              title=f"oracle {pick}" + (" (magnitude)" if pick == "cIRM" else ""), zmin=0, zmax=1.5 if pick == "cIRM" else 1,
              xt="frame", yt="Hz"), 260)
    rows = []
    for name, m in masks.items():
        est = S.istft(m * Y, length=len(x))
        rows.append([name, f"{S.si_sdr(x, est):.1f}"])
    import pandas as pd
    st.dataframe(pd.DataFrame(rows, columns=["oracle mask", "SI-SDR (dB)"]).T, width="stretch")
    st.caption(f"Noisy input SI-SDR {S.si_sdr(x, y):.1f} dB. These are upper bounds — a network only estimates them. "
               "The complex mask can recover the clean signal exactly; real-valued masks keep the noisy phase.")
    play(S.istft(M * Y, length=len(x)), label=f"applying the oracle {pick}")


@viz("w15_phase")
def w15_phase():
    st.markdown("**Does phase matter?** Clean magnitude combined with noisy phase, and the reverse.")
    snr = st.slider("Input SNR (dB)", -10, 10, -5, key=k("w13p-s"))
    x, y, n, _ = _mix(snr, "white", seed=8)
    X, Y = S.stft(x), S.stft(y)
    a = S.istft(np.abs(X) * np.exp(1j * np.angle(Y)), length=len(x))
    b = S.istft(np.abs(Y) * np.exp(1j * np.angle(X)), length=len(x))
    c1, c2 = st.columns(2)
    play(a, label=f"clean magnitude + noisy phase · SI-SDR {S.si_sdr(x, a):.1f} dB", where=c1)
    play(b, label=f"noisy magnitude + clean phase · SI-SDR {S.si_sdr(x, b):.1f} dB", where=c2)
    st.caption("At high SNR noisy phase is nearly harmless (why early DNN enhancement ignored it); at low SNR it caps "
               "quality and SI-SDR — the motivation for complex masks, complex networks (DCCRN, DCUNet) and "
               "time-domain models (Conv-TasNet).")


@viz("w16_pit")
def w16_pit():
    st.markdown("**The permutation problem.** A network separates a two-talker mix into output 1 and output 2 — but "
                "which output should be which speaker?")
    swap = st.toggle("The network happens to output the speakers in the other order", value=True, key=k("w14p-sw"))
    a, _, _ = utterance(2.5, 51, 110)
    b, _, _ = utterance(2.5, 52, 210)
    est = [b + 0.05 * noise("white", len(a), 3), a + 0.05 * noise("white", len(a), 4)] if swap else \
        [a + 0.05 * noise("white", len(a), 3), b + 0.05 * noise("white", len(a), 4)]
    refs = [a, b]
    L = np.array([[-S.si_sdr(r, e) for e in est] for r in refs])
    import pandas as pd
    st.dataframe(pd.DataFrame(L, index=["ref speaker A", "ref speaker B"], columns=["output 1", "output 2"]).round(1),
                 width="stretch")
    fixed = (L[0, 0] + L[1, 1]) / 2
    pit = min(fixed, (L[0, 1] + L[1, 0]) / 2)
    st.markdown(f"Loss with a fixed order: **{fixed:.1f}** · permutation-invariant loss: **{pit:.1f}** (negative SI-SDR, "
                "lower is better)")
    st.caption("With a fixed order the network is punished for a perfectly good separation and learns to output the "
               "average. PIT takes the best permutation per example (uPIT: per utterance), so training works.")
    play(a + b, label="the mixture")


@viz("w16_blur")
def w16_blur():
    st.markdown("**Why generative models?** When several clean signals are plausible for one noisy input, a regression "
                "model (MSE) predicts their *average* — over-smoothed, 'muffled' output.")
    amb = st.slider("Ambiguity (how far apart the plausible answers are)", 0.0, 3.0, 2.0, key=k("w14b-a"))
    rng = np.random.default_rng(0)
    xin = rng.uniform(-2, 2, 600)
    branch = rng.integers(0, 2, 600) * 2 - 1
    yout = np.sin(xin) + amb * branch * 0.5 + rng.normal(0, 0.1, 600)
    grid = np.linspace(-2, 2, 100)
    fig = go.Figure()
    fig.add_scatter(x=xin, y=yout, mode="markers", marker=dict(size=4, opacity=0.4), name="valid clean targets")
    fig.add_scatter(x=grid, y=np.sin(grid), name="MSE regression = conditional mean", line=dict(width=4))
    gs = rng.choice([-1, 1], 100)
    fig.add_scatter(x=grid, y=np.sin(grid) + amb * gs * 0.5, mode="markers", name="generative samples",
                    marker=dict(size=7, symbol="x"))
    show(fig, 300, xaxis_title="noisy observation (1-D toy)", yaxis_title="clean signal")
    st.caption("The regression line lies where no real data is. Generative enhancement (GANs, diffusion, flow "
               "matching, codec LMs) samples one plausible answer instead — sharper, but it can invent detail that "
               "wasn't there (hallucination), which matters for ASR and forensics.")


@viz("w16_diffusion")
def w16_diffusion():
    st.markdown("**Diffusion in 2-D.** Data = a few clusters ('clean speech'). Forward: add noise until it's a blob. "
                "Reverse: follow the score back.")
    steps = st.slider("Reverse steps taken (of 50)", 0, 50, 25, key=k("w14d-s"))
    rng = np.random.default_rng(1)
    centres = np.array([[-2, 0], [2, 0], [0, 2.5]])
    sig_d = 0.25
    T = 50
    sig = np.geomspace(3.0, 0.02, T)
    z = rng.normal(0, 1, (400, 2)) * sig[0]
    for i in range(steps):
        s2 = sig[i] ** 2 + sig_d ** 2
        d = z[:, None] - centres[None]
        w = np.exp(-(d ** 2).sum(-1) / (2 * s2))
        w /= w.sum(1, keepdims=True)
        score = -(w[..., None] * d).sum(1) / s2
        nxt = sig[i + 1] if i + 1 < T else 0
        z = z + (sig[i] ** 2 - nxt ** 2) * score + np.sqrt(max(sig[i] ** 2 - nxt ** 2, 0)) * rng.normal(0, 1, z.shape) * 0.5
    fig = go.Figure(go.Scatter(x=z[:, 0], y=z[:, 1], mode="markers", marker=dict(size=4, opacity=0.6)))
    fig.add_scatter(x=centres[:, 0], y=centres[:, 1], mode="markers", marker=dict(size=14, symbol="star"),
                    name="data modes")
    show(fig, 320, xaxis_range=[-5, 5], yaxis_range=[-4, 5], showlegend=False, title=f"after {steps} reverse steps")
    st.caption("SGMSE-style enhancement does this in the STFT domain, starting from the *noisy* spectrogram plus noise "
               "rather than pure noise, with a network estimating the score conditioned on the noisy input. Each step "
               "is a full network evaluation — tens of steps is what makes diffusion SE expensive.")
