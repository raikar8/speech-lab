"""The model-agnostic evaluation harness used by the real-model notebooks."""
import numpy as np
import pytest

from speechprep import realmodels as R
from speechprep import signals as S


@pytest.fixture(scope="module")
def mixtures():
    clean = [S.synth_utterance(3.0, seed=s)[0] for s in (1, 2)]
    noises = [S.noise("pink", 80000, seed=4), S.noise("white", 80000, seed=5)]
    return R.make_mixtures(clean, noises, snrs=(0, 20), seed=0)


def test_mixtures_hit_the_requested_snr_on_active_speech(mixtures):
    assert len(mixtures) == 4
    for m in mixtures:
        act = R.speech_truth(m.clean, hop=1)
        n = m.noisy - m.clean
        snr = 10 * np.log10(np.mean(m.clean[act] ** 2) / np.mean(n ** 2))
        assert abs(snr - m.snr_db) < 0.01
        assert np.abs(m.clean[:4000]).max() == 0          # padded silence before speech


def test_speech_truth_marks_speech_not_silence():
    c = np.concatenate([np.zeros(8000), S.synth_utterance(3.0, seed=1)[0], np.zeros(8000)])
    t = R.speech_truth(c)
    assert not t[:45].any() and not t[-45:].any() and t.mean() > 0.2


def test_auc_matches_its_definition():
    rng = np.random.default_rng(0)
    t = rng.random(500) < 0.4
    s = t + rng.standard_normal(500)
    brute = np.mean([[a > b or (a == b) * 0.5 for b in s[~t]] for a in s[t]])
    assert abs(R.auc(s, t) - brute) < 1e-9
    assert R.auc(t.astype(float), t) == 1.0


def test_to_frames_holds_chunk_values():
    v = np.array([0.1, 0.9, 0.2])
    f = R.to_frames(v, 512, 10)
    assert f[0] == 0.1 and f[4] == 0.9 and f[9] == 0.2       # frame 4 starts at 640 → chunk 1


def test_vad_benchmark_orders_an_oracle_above_a_coin(mixtures):
    clean_of = {id(m.noisy): m.clean for m in mixtures}
    oracle = lambda x: R.speech_truth(clean_of[id(x)]) * 1.0      # cheats: looks up the clean signal
    coin = lambda x: np.random.default_rng(0).random(len(x) // R.HOP)
    df, curves = R.vad_benchmark(mixtures, {"oracle-ish": oracle, "coin": coin} | R.classical_detectors())
    hi = df[df.snr_db == 20].set_index("detector")
    assert hi.loc["oracle-ish", "auc"] == 1.0 and abs(hi.loc["coin", "auc"] - 0.5) < 0.1
    assert hi.loc["Sohn LLR (week 6)", "auc"] > 0.8
    assert set(curves) == set(df.detector)


def test_asr_benchmark_and_paired_comparison():
    items = [R.AsrItem(np.zeros(16000), "the cat sat on the mat", "s1"),
             R.AsrItem(np.zeros(16000), "hello world", "s2"),
             R.AsrItem(np.zeros(16000), "two dogs", "s2")]
    refs = {id(it.audio): it.ref for it in items}
    perfect = lambda x: refs[id(x)].upper() + "."
    sloppy = lambda x: " ".join(refs[id(x)].split()[:-1])
    df, res, hyps = R.asr_benchmark(items, {"perfect": perfect, "sloppy": sloppy}, n_boot=200)
    t = df.set_index("system")
    assert t.loc["perfect", "WER %"] == 0 and t.loc["sloppy", "del"] == 3
    assert abs(t.loc["sloppy", "WER %"] - 100 * 3 / 10) < 1e-9
    cmp = R.compare_asr(res, "perfect", "sloppy")
    assert cmp["delta WER (b−a) %"] > 0


def test_align_undoes_a_delay():
    x = np.random.default_rng(1).standard_normal(8000)
    y = np.concatenate([np.zeros(160), x])[:8000]
    np.testing.assert_allclose(R.align(x, y)[:7800], x[:7800])
    np.testing.assert_allclose(R.align(x, x), x)


def test_enhancement_benchmark_runs_the_course_enhancers(mixtures):
    df = R.enhancement_benchmark(mixtures[:2], R.course_enhancers())
    assert "noisy (unprocessed)" in set(df.system)
    noisy = df[(df.system == "noisy (unprocessed)") & (df.snr_db == 0)]["SI-SDR (dB)"].item()
    wien = df[(df.system == "Wiener DD (week 13)") & (df.snr_db == 0)]["SI-SDR (dB)"].item()
    assert wien > noisy


def test_librispeech_loader_reads_transcripts_round_robin(tmp_path):
    import soundfile as sf
    for spk in ("19", "26"):
        d = tmp_path / "test-clean" / spk / "100"
        d.mkdir(parents=True)
        lines = []
        for u in range(3):
            key = f"{spk}-100-{u:04d}"
            sf.write(d / f"{key}.flac", np.zeros(8000), 16000)
            lines.append(f"{key} WORD {spk} {u}")
        (d / f"{spk}-100.trans.txt").write_text("\n".join(lines) + "\n")
    items = R.librispeech_items(str(tmp_path), n=4)
    assert len(items) == 4 and [it.speaker for it in items] == ["19", "26", "19", "26"]
    assert all(it.ref == f"WORD {it.speaker} {int(it.key[-4:])}" for it in items)


def test_folder_round_trip_scores_like_the_in_memory_system(tmp_path, mixtures):
    import soundfile as sf
    from scipy.signal import resample_poly
    names = R.write_mixtures(mixtures, str(tmp_path))
    enh = tmp_path / "enhanced"
    enh.mkdir()
    wiener = R.course_enhancers()["Wiener DD (week 13)"]
    for name, m in zip(names, mixtures):                     # an "external tool" writing 48 kHz, delayed output
        y = np.concatenate([np.zeros(100), wiener(m.noisy)])
        sf.write(enh / name.replace(".wav", "_DeepFilterNet3.wav"), resample_poly(y, 3, 1), 48000, subtype="FLOAT")
    df = R.enhancement_benchmark(mixtures, {"in memory": wiener, "folder": R.folder_system(str(enh), mixtures)},
                                 include_noisy=False).set_index(["system", "snr_db"])
    for snr in (0, 20):
        assert abs(df.loc[("folder", snr), "SI-SDR (dB)"] - df.loc[("in memory", snr), "SI-SDR (dB)"]) < 0.5
