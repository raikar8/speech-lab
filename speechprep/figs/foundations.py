"""Figures for weeks 1–3: sound, sampling, spectra, spectrograms, speech production, noise and rooms."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal as sps

from .. import signals as S
from .base import k, noise, play, show, spec_fig, utterance, viz, wave_fig


@viz("w1_wave")
def w1_wave():
    st.markdown("**A pure tone.** Move the sliders, then press play.")
    c1, c2, c3 = st.columns(3)
    f = c1.slider("Frequency (Hz)", 50, 2000, 220, key=k("w1w-f"))
    a = c2.slider("Amplitude", 0.0, 1.0, 0.5, key=k("w1w-a"))
    ph = c3.slider("Phase (degrees)", 0, 360, 0, key=k("w1w-p"))
    t = np.arange(int(0.02 * S.SR)) / S.SR
    y = a * np.sin(2 * np.pi * f * t + np.deg2rad(ph))
    fig = go.Figure(go.Scatter(x=t * 1000, y=y, name="pressure"))
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    show(fig, 260, xaxis_title="time (ms)", yaxis_title="air-pressure deviation", yaxis_range=[-1.05, 1.05],
         title=f"period = {1000 / f:.2f} ms  ·  wavelength in air ≈ {343 / f:.2f} m")
    tt = np.arange(int(1.0 * S.SR)) / S.SR
    play(a * np.sin(2 * np.pi * f * tt + np.deg2rad(ph)), label="1 second of this tone")
    st.caption("Phase changes nothing you can hear for a single tone; it matters when tones are added together.")


@viz("w1_harmonics")
def w1_harmonics():
    st.markdown("**Building a complex tone from harmonics** (the way a voice or an instrument does).")
    c1, c2 = st.columns(2)
    f0 = c1.slider("Fundamental f0 (Hz)", 80, 400, 150, key=k("w1h-f0"))
    n = c2.slider("Number of harmonics", 1, 30, 10, key=k("w1h-n"))
    tilt = st.select_slider("Spectral tilt (how fast harmonics get weaker)", ["flat", "−6 dB/oct", "−12 dB/oct"],
                            "−6 dB/oct", key=k("w1h-t"))
    p = {"flat": 0, "−6 dB/oct": 1, "−12 dB/oct": 2}[tilt]
    t = np.arange(S.SR) / S.SR
    amps = np.array([1 / h ** p for h in range(1, n + 1)])
    y = sum(a * np.sin(2 * np.pi * f0 * h * t) for h, a in zip(range(1, n + 1), amps))
    y = 0.5 * y / np.abs(y).max()
    c1, c2 = st.columns(2)
    with c1:
        show(go.Figure(go.Scatter(x=t[:int(0.02 * S.SR)] * 1000, y=y[:int(0.02 * S.SR)])), 240,
             xaxis_title="time (ms)", title="waveform (20 ms)")
    with c2:
        show(go.Figure(go.Bar(x=f0 * np.arange(1, n + 1), y=20 * np.log10(amps), width=f0 * 0.3)), 240,
             xaxis_title="frequency (Hz)", yaxis_title="level (dB)", title="spectrum: lines at k·f0")
    play(y, label="Same pitch for any number of harmonics — only the timbre (brightness) changes")


@viz("w1_sampling")
def w1_sampling():
    st.markdown("**Sampling and aliasing.** A tone is measured `fs` times per second. Push the tone above fs/2.")
    c1, c2 = st.columns(2)
    f = c1.slider("Tone frequency (Hz)", 100, 7900, 1000, step=100, key=k("w1s-f"))
    fs = c2.select_slider("Sample rate fs (Hz)", [2000, 4000, 8000, 16000], 8000, key=k("w1s-fs"))
    alias = abs(((f + fs / 2) % fs) - fs / 2)
    t = np.linspace(0, 0.005, 2000)
    ts = np.arange(0, 0.005, 1 / fs)
    fig = go.Figure()
    fig.add_scatter(x=t * 1000, y=np.sin(2 * np.pi * f * t), name=f"true {f} Hz tone", line=dict(color="lightgray"))
    fig.add_scatter(x=ts * 1000, y=np.sin(2 * np.pi * f * ts), mode="markers", name="samples",
                    marker=dict(size=8, color="crimson"))
    fig.add_scatter(x=t * 1000, y=np.sin(2 * np.pi * alias * t) * np.sign(np.sin(2 * np.pi * f * ts[1]) *
                    np.sin(2 * np.pi * alias * ts[1]) + 1e-9), name=f"what the samples describe: {alias:.0f} Hz",
                    line=dict(dash="dash", color="crimson"))
    show(fig, 280, xaxis_title="time (ms)")
    if f > fs / 2:
        st.error(f"{f} Hz is above the Nyquist frequency fs/2 = {fs // 2} Hz, so it **aliases** to {alias:.0f} Hz.")
    else:
        st.success(f"{f} Hz is below fs/2 = {fs // 2} Hz: the samples describe it uniquely.")
    tt = np.arange(fs) / fs
    play(0.4 * np.sin(2 * np.pi * f * tt), sr=fs, label=f"What a {fs} Hz system plays back")


@viz("w1_quantization")
def w1_quantization():
    st.markdown("**Bit depth.** Each sample is rounded to one of 2ᵇ levels; the rounding error is noise.")
    b = st.slider("Bits per sample", 2, 16, 4, key=k("w1q-b"))
    t = np.arange(int(0.004 * S.SR)) / S.SR
    x = 0.9 * np.sin(2 * np.pi * 440 * t)
    step = 2 / 2 ** b
    q = np.clip(np.round(x / step) * step, -1, 1 - step)
    fig = go.Figure()
    fig.add_scatter(x=t * 1000, y=x, name="original")
    fig.add_scatter(x=t * 1000, y=q, name=f"{b}-bit", line_shape="hv")
    fig.add_scatter(x=t * 1000, y=q - x, name="error (noise)", line=dict(dash="dot"))
    tt = np.arange(S.SR) / S.SR
    xx = 0.9 * np.sin(2 * np.pi * 440 * tt)
    qq = np.round(xx / step) * step
    snr = S.snr_db(xx, qq)
    show(fig, 260, xaxis_title="time (ms)",
         title=f"measured SNR {snr:.1f} dB · rule of thumb 6.02·b + 1.76 = {6.02 * b + 1.76:.1f} dB")
    play(qq, label=f"440 Hz at {b} bits")


@viz("w1_dft")
def w1_dft():
    st.markdown("**The DFT as a bank of correlations.** Two tones; see the spectrum, and leakage when a tone "
                "falls between bins.")
    c1, c2, c3 = st.columns(3)
    f1 = c1.slider("Tone 1 (Hz)", 100, 3000, 1000, step=25, key=k("w1d-f1"))
    f2 = c2.slider("Tone 2 (Hz)", 100, 3000, 1500, step=25, key=k("w1d-f2"))
    n = c3.select_slider("DFT length N", [64, 128, 256, 512, 1024], 256, key=k("w1d-n"))
    win = st.radio("Window", ["rect", "hann"], horizontal=True, key=k("w1d-w"))
    t = np.arange(n) / S.SR
    x = np.sin(2 * np.pi * f1 * t) + 0.5 * np.sin(2 * np.pi * f2 * t)
    X = np.fft.rfft(x * S.window(win, n))
    f = np.fft.rfftfreq(n, 1 / S.SR)
    fig = go.Figure(go.Scatter(x=f, y=S.db(X / (n / 2)), mode="lines+markers", marker=dict(size=4)))
    show(fig, 280, xaxis_title="frequency (Hz)", yaxis_title="dB", yaxis_range=[-90, 5],
         title=f"bin spacing fs/N = {S.SR / n:.1f} Hz · window {n / S.SR * 1000:.0f} ms")
    st.caption("If a tone isn't an exact multiple of fs/N, its energy leaks into neighbours. The Hann window "
               "trades a wider main lobe for far lower leakage.")


@viz("w1_levels")
def w1_levels():
    levels = [("Threshold of hearing (1 kHz)", 0), ("Quiet bedroom at night", 30), ("Quiet office", 45),
              ("Normal conversation at 1 m", 60), ("Car cabin at highway speed", 70), ("Busy street", 80),
              ("Hearing damage with long exposure", 85), ("Rock concert", 110), ("Threshold of pain", 130)]
    fig = go.Figure(go.Bar(y=[n for n, _ in levels], x=[v for _, v in levels], orientation="h",
                           text=[f"{v} dB SPL" for _, v in levels], textposition="outside"))
    show(fig, 330, xaxis_title="sound pressure level (dB SPL, approximate)", xaxis_range=[0, 150])
    st.caption("Every +20 dB is 10× the pressure; every +10 dB is 10× the power. Typical values, not measurements.")


@viz("w2_framing")
def w2_framing():
    st.markdown("**Framing.** Speech is cut into short overlapping frames; each is multiplied by a window.")
    c1, c2 = st.columns(2)
    fl = c1.slider("Frame length (ms)", 10, 60, 25, key=k("w2f-fl"))
    hp = c2.slider("Hop (ms)", 5, 30, 10, key=k("w2f-hp"))
    x, _, _ = utterance(1.2, 4)
    seg = x[int(0.45 * S.SR):int(0.55 * S.SR)]
    t = np.arange(len(seg)) / S.SR * 1000
    fig = go.Figure(go.Scatter(x=t, y=seg, name="signal", line=dict(color="gray", width=1)))
    L, H = int(fl * S.SR / 1000), int(hp * S.SR / 1000)
    for i, s in enumerate(range(0, len(seg) - L, H)):
        w = S.window("hann", L) * np.abs(seg).max()
        fig.add_scatter(x=t[s:s + L], y=w, name=f"frame {i}", line=dict(width=1), showlegend=False)
    show(fig, 260, xaxis_title="time (ms)", title=f"{1000 / hp:.0f} frames per second · overlap "
                                                   f"{max(0, 1 - hp / fl):.0%}")


@viz("w2_tradeoff")
def w2_tradeoff():
    st.markdown("**The time–frequency trade-off.** Two close tones (1000 & 1060 Hz) and a click at 0.5 s.")
    t = np.arange(int(1.0 * S.SR)) / S.SR
    x = 0.4 * np.sin(2 * np.pi * 1000 * t) + 0.4 * np.sin(2 * np.pi * 1060 * t)
    x[int(0.5 * S.SR):int(0.5 * S.SR) + 4] += 3
    n = st.select_slider("Window length (samples at 16 kHz)", [64, 128, 256, 512, 1024, 2048], 512, key=k("w2t-n"))
    fig = spec_fig(x, n_fft=n, hop=max(16, n // 8), fmax=2500,
                   title=f"window {n / 16:.0f} ms · frequency resolution ≈ {S.SR / n:.0f} Hz")
    show(fig, 300)
    st.caption("Short windows show the click sharply but blur the two tones into one; long windows separate the "
               "tones but smear the click. You cannot have both — that's the uncertainty principle of the STFT.")


@viz("w2_speech_spec")
def w2_speech_spec():
    seed = st.slider("Utterance (random seed)", 0, 20, 2, key=k("w2s-seed"))
    x, mask, segs = utterance(3.0, seed)
    show(wave_fig(x, mask=mask, title="waveform (green = speech)"), 200)
    show(spec_fig(x, n_fft=512, hop=128, fmax=8000, title="spectrogram (25 ms Hann-like window, 8 ms hop)"), 300)
    play(x, label="Synthetic 'speech': vowels with formants and pitch, fricatives, pauses")
    st.caption("Horizontal stripes in vowels = harmonics of the pitch; darker broad bands = formants; "
               "fuzzy high-frequency patches = fricatives (noise); blank columns = pauses.")


@viz("w2_mel")
def w2_mel():
    c1, c2 = st.columns(2)
    n_mels = c1.slider("Mel bands", 8, 128, 40, key=k("w2m-n"))
    n_fft = 512
    fb = S.mel_filterbank(n_mels, n_fft)
    f = np.fft.rfftfreq(n_fft, 1 / S.SR)
    fig = go.Figure()
    for i in range(0, n_mels, max(1, n_mels // 40)):
        fig.add_scatter(x=f, y=fb[i], showlegend=False, line=dict(width=1))
    with c1:
        show(fig, 260, xaxis_title="Hz", title="triangular mel filters (narrow at low f, wide at high f)")
    hz = np.linspace(0, 8000, 200)
    with c2:
        show(go.Figure(go.Scatter(x=hz, y=S.hz_to_mel(hz))), 260, xaxis_title="Hz", yaxis_title="mel",
             title="mel = 2595·log10(1 + f/700)")


@viz("w2_features")
def w2_features():
    x, _, _ = utterance(3.0, 2)
    lm = S.log_mel(x, n_mels=40)
    mf = S.mfcc(x)
    c1, c2 = st.columns(2)
    with c1:
        show(go.Figure(go.Heatmap(z=lm.T, colorscale="Viridis", colorbar=dict(thickness=8))), 260,
             title="log-mel (40 bands): what modern networks eat", xaxis_title="frame (10 ms)", yaxis_title="mel band")
    with c2:
        show(go.Figure(go.Heatmap(z=mf.T[1:], colorscale="RdBu", zmid=0, colorbar=dict(thickness=8))), 260,
             title="MFCC 1–12: decorrelated, compact (GMM era)", xaxis_title="frame (10 ms)", yaxis_title="coefficient")


@viz("w3_source_filter")
def w3_source_filter():
    st.markdown("**Source × filter = speech.** The vocal folds make a buzz rich in harmonics; the vocal tract "
                "shapes it with resonances (formants).")
    c1, c2 = st.columns(2)
    v = c1.selectbox("Vowel", list(S.VOWELS), index=4, key=k("w3sf-v"))
    f0 = c2.slider("Pitch f0 (Hz)", 70, 300, 120, key=k("w3sf-f0"))
    y = S.vowel(v, f0, 0.6)
    n = 2048
    seg = y[2000:2000 + n] * S.window("hann", n)
    f = np.fft.rfftfreq(n, 1 / S.SR)
    spec = S.db(np.fft.rfft(seg))
    a = [1.0]
    for fm, bw in zip(S.VOWELS[v], S.BANDWIDTHS):
        r = np.exp(-np.pi * bw / S.SR)
        a = np.convolve(a, [1, -2 * r * np.cos(2 * np.pi * fm / S.SR), r * r])
    _, H = sps.freqz([1], a, worN=f, fs=S.SR)
    Hd = S.db(H)
    fig = go.Figure()
    fig.add_scatter(x=f, y=spec - spec.max(), name="output spectrum (harmonics)", line=dict(width=1))
    fig.add_scatter(x=f, y=Hd - Hd.max(), name="vocal-tract filter (formants)", line=dict(width=3))
    for i, fm in enumerate(S.VOWELS[v]):
        fig.add_vline(x=fm, line_dash="dot", annotation_text=f"F{i + 1}")
    show(fig, 300, xaxis_title="frequency (Hz)", yaxis_title="dB", xaxis_range=[0, 4500], yaxis_range=[-70, 5])
    play(y, label=f"/{v}/ at {f0} Hz")


@viz("w3_vowel_chart")
def w3_vowel_chart():
    names = list(S.VOWELS)
    f1 = [S.VOWELS[n][0] for n in names]
    f2 = [S.VOWELS[n][1] for n in names]
    fig = go.Figure(go.Scatter(x=f2, y=f1, mode="markers+text", text=names, textposition="top center",
                               marker=dict(size=12)))
    show(fig, 360, xaxis_title="F2 (Hz) — tongue front ← → back", yaxis_title="F1 (Hz) — tongue high ↑ low ↓",
         xaxis_autorange="reversed", yaxis_autorange="reversed", title="The vowel space (average adult values)")
    st.caption("Plotting F1 against F2 reproduces the phonetician's vowel chart: F1 tracks jaw opening, F2 tracks "
               "how far forward the tongue is. Two numbers identify a vowel — the first 'feature extractor'.")


@viz("w3_lpc")
def w3_lpc():
    v = st.selectbox("Vowel", list(S.VOWELS), index=0, key=k("w3l-v"))
    p = st.slider("LPC order p", 2, 30, 16, key=k("w3l-p"))
    y = S.vowel(v, 110, 0.5)
    n = 512
    seg = y[3000:3000 + n] * S.window("hamming", n)
    r = np.correlate(seg, seg, "full")[n - 1:n + p]
    a = np.linalg.solve(np.array([[r[abs(i - j)] for j in range(p)] for i in range(p)]) + 1e-9 * np.eye(p), r[1:p + 1])
    A = np.r_[1, -a]
    f = np.fft.rfftfreq(n, 1 / S.SR)
    _, H = sps.freqz([1], A, worN=f, fs=S.SR)
    spec = S.db(np.fft.rfft(seg))
    env = S.db(H)
    fig = go.Figure()
    fig.add_scatter(x=f, y=spec - spec.max(), name="spectrum", line=dict(width=1))
    fig.add_scatter(x=f, y=env - env.max(), name=f"LPC envelope (order {p})", line=dict(width=3))
    roots = np.roots(A)
    roots = roots[np.imag(roots) > 0]
    est = sorted(np.angle(roots) * S.SR / (2 * np.pi))
    show(fig, 280, xaxis_title="Hz", yaxis_title="dB", xaxis_range=[0, 5000], yaxis_range=[-70, 5])
    st.caption("Estimated resonances from the LPC polynomial roots: " +
               ", ".join(f"{e:.0f} Hz" for e in est[:4]) + f" · true formants {S.VOWELS[v]}. "
               "Rule of thumb: order ≈ sr/1000 + 2.")


@viz("w3_pitch")
def w3_pitch():
    f0 = st.slider("True pitch (Hz)", 70, 300, 140, key=k("w3p-f0"))
    y = S.vowel("ɑ (father)", f0, 0.3)
    n = 640
    seg = y[1600:1600 + n]
    ac = np.correlate(seg, seg, "full")[n - 1:]
    ac /= ac[0]
    lags = np.arange(n) / S.SR * 1000
    lo, hi = int(S.SR / 400), int(S.SR / 60)
    best = lo + np.argmax(ac[lo:hi])
    fig = go.Figure(go.Scatter(x=lags, y=ac))
    fig.add_vline(x=best / S.SR * 1000, line_dash="dash", annotation_text=f"peak → {S.SR / best:.1f} Hz")
    show(fig, 260, xaxis_title="lag (ms)", yaxis_title="normalised autocorrelation", xaxis_range=[0, 20],
         title="Autocorrelation pitch detection: the first big peak after lag 0 is one pitch period")


@viz("w3_noise_types")
def w3_noise_types():
    n = 2 * S.SR
    fig = go.Figure()
    kinds = S.NOISE_KINDS
    for kd in kinds:
        f, P = sps.welch(noise(kd, n), S.SR, nperseg=1024)
        fig.add_scatter(x=f[1:], y=10 * np.log10(P[1:] + 1e-20), name=kd)
    show(fig, 300, xaxis_type="log", xaxis_title="Hz (log)", yaxis_title="power spectral density (dB/Hz)",
         title="Noise colours: where each kind puts its energy")
    pick = st.radio("Listen", kinds, horizontal=True, key=k("w3n-pick"))
    play(0.2 * noise(pick, n), label=pick)
    st.caption("Car-cabin noise is almost all below ~300 Hz, which is why classic in-car systems high-pass the "
               "microphone; babble is the hardest because it *is* speech.")


@viz("w3_snr")
def w3_snr():
    c1, c2 = st.columns(2)
    snr = c1.slider("SNR (dB)", -10, 30, 5, key=k("w3s-snr"))
    kd = c2.selectbox("Noise", S.NOISE_KINDS, index=3, key=k("w3s-n"))
    x, mask, _ = utterance(3.0, 5)
    y, _ = S.mix_at_snr(x, noise(kd, len(x)), snr, mask)
    show(spec_fig(y, fmax=8000, title=f"speech + {kd} noise at {snr} dB SNR"), 280)
    play(0.3 * y / np.abs(y).max(), label="noisy")
    st.caption("SNR = 10·log10(speech power / noise power). 0 dB means equal power; each −10 dB makes the noise "
               "10× more powerful relative to speech.")


@viz("w3_reverb")
def w3_reverb():
    rt = st.slider("RT60 (seconds to decay by 60 dB)", 0.0, 1.5, 0.5, step=0.05, key=k("w3r-rt"))
    x, _, _ = utterance(2.5, 6)
    if rt > 0:
        h = S.synth_rir(rt)
        sch = np.cumsum(h[::-1] ** 2)[::-1]
        edc = 10 * np.log10(sch / sch[0] + 1e-20)
        t = np.arange(len(h)) / S.SR
        c1, c2 = st.columns(2)
        with c1:
            show(go.Figure(go.Scatter(x=t, y=h, line=dict(width=1))), 220, xaxis_title="s", title="room impulse response")
        with c2:
            fig = go.Figure(go.Scatter(x=t, y=edc))
            fig.add_hline(y=-60, line_dash="dot")
            show(fig, 220, xaxis_title="s", yaxis_title="dB", yaxis_range=[-80, 2], title="Schroeder decay curve")
    y = S.reverberate(x, rt)
    show(spec_fig(y, fmax=8000, title="reverberant speech: energy smears to the right"), 240)
    c1, c2 = st.columns(2)
    play(x, label="dry", where=c1)
    play(y, label=f"RT60 = {rt:.2f} s", where=c2)
