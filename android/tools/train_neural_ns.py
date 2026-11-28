"""Train the capstone's RNNoise-style band-gain network and export it for the phone.

    # real data (recommended): folders of clean-speech and noise WAVs (any rate; resampled to 16 kHz)
    python android/tools/train_neural_ns.py --clean-dir /data/clean --noise-dir /data/noise --steps 6000

    # no data at hand: synthetic speech from speechprep (works, but generalises worse to real voices)
    python android/tools/train_neural_ns.py --synthetic --steps 2000

Writes (by default into android/models/neural_ns/):
    neural_ns.pt          PyTorch weights
    neural_ns.onnx        streaming step model: (features[1,1,48], h_in[2,1,96]) → (gains[1,1,24], h_out[2,1,96])
    neural_ns_ref.bin     test vectors for the Java core test (copied into android/app/src/test/resources/)
    report.json           validation metrics vs the Wiener baseline

Copy neural_ns.onnx to the phone next to the Whisper files (see android/README.md), then pick "Neural" or
"A/B per turn" in the app.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from speechprep import neural_ns as N  # noqa: E402
from speechprep import signals as S  # noqa: E402


# ------------------------------------------------------------------ data
def load_dir(d: str, max_files: int, min_s: float, rng) -> list[np.ndarray]:
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    files = sorted(glob.glob(os.path.join(d, "**", "*.wav"), recursive=True))
    rng.shuffle(files)
    out = []
    for f in files[:max_files]:
        try:
            sr, x = wavfile.read(f)
        except Exception:
            continue
        integer = np.issubdtype(x.dtype, np.integer)
        x = x.astype(np.float64)
        if x.ndim > 1:
            x = x.mean(1)
        if integer:
            x /= 32768.0
        if sr != N.SR:
            g = np.gcd(sr, N.SR)
            x = resample_poly(x, N.SR // g, sr // g)
        if len(x) >= min_s * N.SR and np.abs(x).max() > 1e-4:
            out.append(x)
    return out


def synthetic_pool(n: int, seconds: float, rng) -> tuple[list, list]:
    clean = [S.synth_utterance(seconds, seed=int(rng.integers(1 << 30)), f0=float(rng.uniform(90, 240)))[0]
             for _ in range(n)]
    kinds = [k for k in S.NOISE_KINDS]
    noise = [S.noise(kinds[i % len(kinds)], int(20 * N.SR), seed=i) for i in range(4 * len(kinds))]
    return clean, noise


def crop(x: np.ndarray, n: int, rng) -> np.ndarray:
    if len(x) <= n:
        return np.r_[x, np.zeros(n - len(x))]
    s = int(rng.integers(0, len(x) - n))
    return x[s:s + n]


def speech_segment(clean, n: int, rng, extra=None) -> np.ndarray:
    """A training segment of clean speech. Short corpora clips (VCTK, as in MS-SNSD's clean_train, are ~3 s with
    almost no pauses) are concatenated with real pauses and per-clip level changes, so the network also sees
    long-form speech; ``extra`` (e.g. synthetic utterances) is mixed in occasionally."""
    if extra and rng.random() < 0.1:
        return crop(extra[int(rng.integers(len(extra)))], n, rng)
    if rng.random() < 0.4:
        return crop(clean[int(rng.integers(len(clean)))], n, rng)
    parts, total = [], 0
    while total < n:
        x = clean[int(rng.integers(len(clean)))] * 10 ** (rng.uniform(-6, 6) / 20)
        gap = np.zeros(int(rng.uniform(0.05, 1.0) * N.SR))
        parts += [x, gap]
        total += len(x) + len(gap)
    return crop(np.concatenate(parts), n, rng)


def make_batch(clean, noise, batch: int, seconds: float, rng, extra=None):
    n = int(seconds * N.SR)
    feats, targets, vads = [], [], []
    for _ in range(batch):
        c = speech_segment(clean, n, rng, extra)
        if rng.random() < 0.15:                       # some pure-noise examples: the target is "suppress everything"
            c = c * 0
        d = crop(noise[int(rng.integers(len(noise)))], n, rng)
        # mostly −5…30 dB, plus some nearly clean input so the net learns to leave clean speech alone
        snr = rng.uniform(30, 50) if rng.random() < 0.1 else rng.uniform(-5, 30)
        y = S.mix_at_snr(c, d, snr)[0] if np.any(c) else d / (S.rms(d) + 1e-9) * 0.03
        level = 10 ** (rng.uniform(-40, -15) / 20) / (S.rms(y) + 1e-9)   # random input level
        y, c = y * level, c * level
        if rng.random() < 0.3:                        # mild spectral tilt: different microphones
            tilt = rng.uniform(-0.6, 0.6)
            y = np.r_[y[0], y[1:] + tilt * y[:-1]]
            c = np.r_[c[0], c[1:] + tilt * c[:-1]]
        P = N.frames_power(y)
        feats.append(N.features_from_power(P))
        targets.append(N.ideal_band_gains(c, y))
        vads.append((N.frames_power(c) @ N.W_BANDS.T).sum(1) > 1e-6)
    return np.stack(feats), np.stack(targets), np.stack(vads)


# ------------------------------------------------------------------ evaluation
def wiener_reference(y: np.ndarray) -> np.ndarray:
    """Python port of the Java Wiener path (decision-directed, minimum statistics with start-up averaging)."""
    w = N.window()
    hist, ola = np.zeros(N.WIN), np.zeros(N.WIN)
    n = len(y) // N.HOP
    smooth = np.zeros(N.BINS)
    minbuf = np.full((120, N.BINS), np.inf)
    start = np.zeros(N.BINS)
    a2 = np.zeros(N.BINS)
    out = np.zeros(n * N.HOP)
    for m in range(n):
        hist = np.r_[hist[N.HOP:], y[m * N.HOP:(m + 1) * N.HOP]]
        X = np.fft.rfft(hist * w)
        P = X.real ** 2 + X.imag ** 2
        smooth = P if m <= 1 else 0.85 * smooth + 0.15 * P
        if m >= 15:
            minbuf[m % 120] = smooth
        if 1 <= m < 120:
            start += P
            noise = np.maximum(start / m, 1e-12)
        elif m == 0:
            noise = np.maximum(P, 1e-12)
        else:
            noise = np.maximum(1.5 * minbuf.min(0), 1e-12)
        gamma = P / noise
        xi = np.maximum(0.98 * a2 / noise + 0.02 * np.maximum(gamma - 1, 0), 10 ** -2.5)
        g = np.maximum(xi / (1 + xi), 10 ** (-15 / 20))
        a2 = g * g * P
        ola += np.fft.irfft(X * g, N.WIN) * w
        out[m * N.HOP:(m + 1) * N.HOP] = ola[:N.HOP]
        ola = np.r_[ola[N.HOP:], np.zeros(N.HOP)]
    return out


def evaluate(model, clean, noise, rng, n: int = 40, snrs=(0, 5, 10, 20)) -> dict:
    """Mean SI-SDR / STOI of noisy, Wiener and neural over ``n`` held-out mixtures, overall and per input SNR."""
    from speechprep.evaluation import stoi
    rows = {"noisy": [], "wiener": [], "neural": []}
    stois = {"noisy": [], "wiener": [], "neural": []}
    snr_of = []
    lat = N.HOP  # the framing delays the output by one hop relative to the input in both paths
    for i in range(n):
        c = crop(clean[int(rng.integers(len(clean)))], 4 * N.SR, rng)
        d = crop(noise[int(rng.integers(len(noise)))], 4 * N.SR, rng)
        snr = float(snrs[i % len(snrs)])
        snr_of.append(snr)
        y, _ = S.mix_at_snr(c, d, snr)
        k = 0.05 / (S.rms(y) + 1e-9)
        y, c = y * k, c * k
        outs = {"noisy": y, "wiener": wiener_reference(y), "neural": N.enhance_offline(model, y)}
        for k, o in outs.items():
            if k != "noisy":
                o = o[lat:]
            m = min(len(o), len(c)) - N.HOP
            rows[k].append(S.si_sdr(c[:m], o[:m]))
            s = stoi(c[:m], o[:m])
            if s is not None:
                stois[k].append(s)
    rep = {k: {"si_sdr_db": float(np.mean(v))} for k, v in rows.items()}
    for k, v in stois.items():
        if len(v) == len(snr_of):
            rep[k]["stoi"] = float(np.mean(v))
    snr_of = np.array(snr_of)
    rep["si_sdr_db_by_input_snr"] = {k: {f"{s:g} dB": float(np.mean(np.array(v)[snr_of == s])) for s in snrs}
                                     for k, v in rows.items()}
    return rep


# ------------------------------------------------------------------ export
def export(model, out_dir: Path, ref_audio: np.ndarray) -> None:
    import torch

    class Step(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, feats, h_in):
            g, h = self.m(feats, h_in)
            return g, h

    step = Step(model).eval()
    f0 = torch.zeros(1, 1, N.N_FEAT)
    h0 = torch.zeros(2, 1, N.HIDDEN)
    onnx_path = out_dir / "neural_ns.onnx"
    torch.onnx.export(step, (f0, h0), str(onnx_path), input_names=["features", "h_in"],
                      output_names=["gains", "h_out"], opset_version=17, dynamo=False)
    # parity: torch vs ONNX Runtime, streamed frame by frame through the real framing
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    ref = N.StreamingRef()
    h = np.zeros((2, 1, N.HIDDEN), np.float32)
    feats, gains, outs = [], [], []
    n = len(ref_audio) // N.HOP
    for m in range(n):
        X, f = ref.analyse(ref_audio[m * N.HOP:(m + 1) * N.HOP])
        g, h = sess.run(None, {"features": f[None, None, :], "h_in": h})
        feats.append(f)
        gains.append(g[0, 0])
        outs.append(ref.synthesise(X, g[0, 0]))
    with torch.no_grad():
        g_t, _ = model(torch.from_numpy(np.stack(feats))[None])
    err = float(np.abs(g_t[0].numpy() - np.stack(gains)).max())
    print(f"ONNX vs torch (streamed, {n} frames): max |Δgain| = {err:.2e}")
    assert err < 1e-4, err
    # test vectors for the Java core: input audio, features, gains and expected output per hop
    with open(out_dir / "neural_ns_ref.bin", "wb") as fh:
        fh.write(struct.pack("<iiii", n, N.HOP, N.N_FEAT, N.NB))
        fh.write(np.asarray(ref_audio[:n * N.HOP], "<f4").tobytes())
        fh.write(np.asarray(np.stack(feats), "<f4").tobytes())
        fh.write(np.asarray(np.stack(gains), "<f4").tobytes())
        fh.write(np.asarray(np.concatenate(outs), "<f4").tobytes())
    print("wrote", onnx_path, out_dir / "neural_ns_ref.bin")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir")
    ap.add_argument("--noise-dir")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--max-files", type=int, default=4000)
    ap.add_argument("--out", default=str(ROOT / "android" / "models" / "neural_ns"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-clean-dir", help="held-out clean speech (default: 5%% of --clean-dir)")
    ap.add_argument("--val-noise-dir", help="held-out noise types (default: 10%% of --noise-dir)")
    a = ap.parse_args()
    import torch
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if a.synthetic or not (a.clean_dir and a.noise_dir):
        clean, noise = synthetic_pool(300, 6.0, rng)
        print(f"synthetic data: {len(clean)} utterances, {len(noise)} noise clips")
    else:
        clean = load_dir(a.clean_dir, a.max_files, 1.0, rng)
        noise = load_dir(a.noise_dir, a.max_files, 2.0, rng)
        print(f"loaded {len(clean)} clean and {len(noise)} noise files in {time.time() - t:.0f} s")
    n_val = max(2, len(clean) // 20)
    clean_val, clean_tr = clean[:n_val], clean[n_val:]
    noise_val, noise_tr = noise[:max(2, len(noise) // 10)], noise[max(2, len(noise) // 10):]
    if a.val_clean_dir:                       # a separate test set: unseen speakers / noise types
        clean_val, clean_tr = load_dir(a.val_clean_dir, 200, 1.0, rng), clean
    if a.val_noise_dir:
        noise_val, noise_tr = load_dir(a.val_noise_dir, 200, 2.0, rng), noise
    # ~10 % synthetic long-form utterances (source-filter speech with real pauses) for speech-style diversity
    extra = None if (a.synthetic or not a.clean_dir) else synthetic_pool(60, 8.0, rng)[0]
    print(f"train: {len(clean_tr)} clean / {len(noise_tr)} noise · validation: {len(clean_val)} / {len(noise_val)}")
    model = N.make_model()
    print(f"model: {N.count_params(model):,} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.steps, pct_start=0.1)
    t = time.time()
    for step in range(1, a.steps + 1):
        f, g, v = make_batch(clean_tr, noise_tr, a.batch, a.seconds, rng, extra)
        pred, _ = model(torch.from_numpy(f))
        tg = torch.from_numpy(g)
        # RNNoise-style loss: errors on sqrt(gain) (perceptual compression) plus a 4th-power term against big misses
        diff = torch.sqrt(pred + 1e-6) - torch.sqrt(tg + 1e-6)
        loss = (diff ** 2).mean() + 10 * (diff ** 4).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.4f}  {time.time() - t:.0f} s", flush=True)
    model.eval()
    torch.save(model.state_dict(), out / "neural_ns.pt")
    rep = evaluate(model, clean_val, noise_val, np.random.default_rng(123))
    rep["data"] = "synthetic" if (a.synthetic or not a.clean_dir) else {
        "clean_dir": a.clean_dir, "noise_dir": a.noise_dir, "val_clean_dir": a.val_clean_dir,
        "val_noise_dir": a.val_noise_dir, "train_files": [len(clean_tr), len(noise_tr)],
        "val_files": [len(clean_val), len(noise_val)]}
    rep["steps"] = a.steps
    rep["params"] = N.count_params(model)
    print(json.dumps(rep, indent=2))
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    ref_audio = S.mix_at_snr(S.synth_utterance(2.0, seed=77)[0], S.noise("pink", 32000, seed=5), 5)[0] * 0.1
    export(model, out, ref_audio)


if __name__ == "__main__":
    main()
