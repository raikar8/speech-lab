"""Second capstone: the Python side of the neural noise suppressor (the Java side is checked by CoreTest)."""
import importlib.util
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from speechprep import neural_ns as N
from speechprep import signals as S

ROOT = Path(__file__).resolve().parents[1]


def test_band_matrix_is_a_partition_of_unity():
    W = N.W_BANDS
    assert W.shape == (N.NB, N.BINS)
    np.testing.assert_allclose(W.sum(0), 1.0)
    assert np.all(W >= 0)


def test_batch_features_equal_streaming_features():
    x = S.synth_utterance(3.0, seed=3)[0] + 0.01 * np.random.default_rng(3).standard_normal(48000)
    assert np.abs(x).max() > 0.05
    batch = N.features_from_power(N.frames_power(x))
    ref = N.StreamingRef()
    stream = np.stack([ref.analyse(x[m * N.HOP:(m + 1) * N.HOP])[1] for m in range(len(x) // N.HOP)])
    np.testing.assert_allclose(batch, stream, atol=1e-6)


def test_unity_gains_reconstruct_the_input_with_one_hop_delay():
    x = np.random.default_rng(0).standard_normal(8000) * 0.1
    ref = N.StreamingRef(g_min_db=-100)
    out = []
    for m in range(len(x) // N.HOP):
        X, _ = ref.analyse(x[m * N.HOP:(m + 1) * N.HOP])
        out.append(ref.synthesise(X, np.ones(N.NB)))
    y = np.concatenate(out)
    np.testing.assert_allclose(y[N.HOP:], x[:len(y) - N.HOP], atol=1e-9)


def test_ideal_gains_are_one_for_clean_and_small_for_noise():
    c = S.synth_utterance(3.0, seed=1)[0]
    assert np.abs(c).max() > 0.05
    g = N.ideal_band_gains(c, c)
    E = N.frames_power(c) @ N.W_BANDS.T
    active = E > 1e-4                                   # silent bands are 0/eps -> target 0, which is fine
    assert active.mean() > 0.1 and np.all(g[active] > 0.999)
    n = np.random.default_rng(1).standard_normal(len(c)) * 0.1
    assert N.ideal_band_gains(np.zeros_like(n), n).max() < 1e-3


def test_java_reference_file_is_consistent():
    p = ROOT / "android" / "app" / "src" / "test" / "resources" / "neural_ns_ref.bin"
    b = p.read_bytes()
    frames, hop, nfeat, nb = struct.unpack("<iiii", b[:16])
    assert (hop, nfeat, nb) == (N.HOP, N.N_FEAT, N.NB)
    off = 16
    audio = np.frombuffer(b, "<f4", frames * hop, off)
    off += 4 * frames * hop
    feats = np.frombuffer(b, "<f4", frames * nfeat, off).reshape(frames, nfeat)
    off += 4 * frames * nfeat
    gains = np.frombuffer(b, "<f4", frames * nb, off).reshape(frames, nb)
    off += 4 * frames * nb
    expected = np.frombuffer(b, "<f4", frames * hop, off)
    ref = N.StreamingRef()
    out = []
    for m in range(frames):
        X, f = ref.analyse(audio[m * hop:(m + 1) * hop].astype(np.float64))
        np.testing.assert_allclose(f, feats[m], atol=1e-5)
        out.append(ref.synthesise(X, gains[m]))
    np.testing.assert_allclose(np.concatenate(out), expected, atol=1e-6)


def test_training_runs_and_exports(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    spec = importlib.util.spec_from_file_location("trainer", ROOT / "android" / "tools" / "train_neural_ns.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    sys.argv = ["train", "--synthetic", "--steps", "12", "--batch", "4", "--seconds", "1.0", "--out", str(tmp_path)]
    tr.main()
    assert (tmp_path / "neural_ns.onnx").exists() and (tmp_path / "neural_ns_ref.bin").exists()
    assert (tmp_path / "report.json").exists()
