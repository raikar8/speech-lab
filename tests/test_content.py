"""Content integrity: reading list, cross-references, glossary, history, capstone log parsing."""
import re

from speechprep import capstone, content, glossary, history, papers, plan


def test_reading_list_parses_and_every_week_has_sources():
    ps = papers.all_papers()
    assert len(ps) >= 100
    assert {p.section for p in ps} == {f"W{i}" for i in range(1, plan.TOTAL_WEEKS + 1)}
    assert all(p.url.startswith("https://") for p in ps)
    assert len({p.pid for p in ps}) == len(ps)


def test_sources_cited_on_pages_exist():
    titles = set(papers.by_title())
    src = open("app_pages/compare.py", encoding="utf-8").read()
    cited = re.findall(r'"([^"]+)"', src[src.index("sources(["):src.index("Primary sources cited")])
    missing = [c for c in cited if c not in titles]
    assert not missing, missing


def test_glossary_and_history_point_at_real_weeks():
    weeks = content.weeks()
    assert len(glossary.TERMS) >= 120
    assert all(w in weeks for _, w in glossary.TERMS.values())
    for tech, ms in history.MILESTONES.items():
        assert tech in history.ERAS and tech in history.PIPELINES and tech in history.LESSONS
        for year, name, era, what, wk in ms:
            assert era in history.ERAS[tech], (tech, name, era)
            assert wk in weeks and 1940 < year <= 2026


def test_every_exercise_maps_to_a_scheduled_day():
    for e in content.exercises().values():
        assert 1 <= e.week <= plan.TOTAL_WEEKS and 1 <= e.day <= 5, e.key
        assert e.test_path.exists() and e.solution_path.exists(), e.key


def test_capstone_parses_the_android_csv_format():
    header = ("turn,speech_start,speech_end,endpoint,asr_done,llm_first_token,llm_done,tts_first_audio,audio_ms,asr_ms,"
              "asr_rtf,llm_tokens,ns_on,platform_fx,timeout_ms,llm_backend,transcript,reply")
    rows = ['1,100.0,1500.0,2210.5,2600.0,2950.0,3400.0,3080.0,1900.0,389.5,0.205,12,1,0,700,"MediaPipe LLM (on-device)",'
            '"what time is it","It is 10:15, ""roughly""."',
            '2,5000.0,6200.0,6900.0,7300.0,7310.0,7311.0,,1700.0,400.0,0.235,3,1,0,700,"rule",""," "']
    df = capstone.load_turns(("\n".join([header] + rows) + "\n").encode())
    s = capstone.summary(df).set_index("stage")
    assert s.loc["end-of-turn wait", "n"] == 2 and abs(s.loc["end-of-turn wait", "p50 ms"] - 705.25) < 1e-6
    assert s.loc["total", "n"] == 1 and abs(s.loc["total", "p50 ms"] - 1580.0) < 1e-6
    assert df.reply[0] == 'It is 10:15, "roughly".'
    assert not capstone.summary(capstone.example_turns()).empty
