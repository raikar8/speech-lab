from helpers import key_of, load

m = load(key_of(__file__))
T1 = dict(speech_end=1000, endpoint=1500, asr_done=1700, llm_first_token=2100, llm_done=3000, tts_first_audio=2250)
T2 = dict(speech_end=0, endpoint=300, asr_done=350, llm_first_token=None, tts_first_audio=None)


def test_stage_latencies():
    s = m.stage_latencies(T1)
    assert s == {"end-of-turn wait": 500, "ASR": 200, "LLM first token": 400, "TTS first audio": 150, "total": 1250}
    assert set(m.stage_latencies(T2)) == {"end-of-turn wait", "ASR"}


def test_summary():
    s = m.summarize([T1, T2, T1])
    assert s["end-of-turn wait"]["n"] == 3 and s["total"]["n"] == 2
    assert s["ASR"]["p50"] == 200
    assert m.dominant_stage(s) == "end-of-turn wait"
