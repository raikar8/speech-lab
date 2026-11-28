"""Open every page through the app's navigation and check it renders without exceptions."""
import os
import tempfile
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("SPEECHLAB_PROGRESS", str(Path(tempfile.mkdtemp()) / "progress.json"))


def _pages():
    from speechprep.plan import LABS
    from speechprep.ui import PAGES
    paths = [p for p in PAGES.values() if (ROOT / p).exists()]
    paths += [v[1] for v in LABS.values() if (ROOT / v[1]).exists()]
    return paths


def _run(path, state=None):
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    for k, v in (state or {}).items():
        at.session_state[k] = v
    at.switch_page(path)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    return at


@pytest.mark.parametrize("path", _pages())
def test_page_renders(path):
    _run(path)


def _sections():
    from speechprep import content
    return [(wk, d.day) for wk, w in content.weeks().items() for d in w.days]


@pytest.mark.parametrize("week,day", _sections())
def test_theory_section_renders(week, day):
    """Every theory day renders, including all its live figures and diagrams."""
    _run("app_pages/theory.py", {"theory_week": week, "theory_day": day})


def test_all_viz_keys_exist():
    import re
    from speechprep import content, figures
    used = set()
    for w in content.weeks().values():
        for d in w.days:
            used |= set(re.findall(r"```viz[ \t]+(\S+)", d.body))
        for q in w.questions:
            used |= set(re.findall(r"```viz[ \t]+(\S+)", q.answer))
    missing = used - set(figures.keys())
    assert not missing, missing


def test_weeks_complete():
    from speechprep import content, plan
    ws = content.weeks()
    assert sorted(ws) == list(range(1, plan.TOTAL_WEEKS + 1))
    for wk, w in ws.items():
        assert len(w.days) == 5, wk
        assert len(w.questions) >= 6, wk
        assert w.project, wk
        assert w.lab in plan.LABS, (wk, w.lab)
        assert {q.day for q in w.questions} == {1, 2, 3, 4, 5}, wk
