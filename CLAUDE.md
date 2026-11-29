# Speech Lab — instructions for Claude

- What this is: a 26-week speech-technology course app (Streamlit). Package `speechprep/`, pages `app_pages/`,
  curriculum in `content/weeks/wNN.md` (frontmatter, `## D1`–`## D5`, `## Project`, `## Questions` with `??` lines),
  sources in `content/reading.md`, Android capstones in `android/`.
- Sources: peer-reviewed papers, standards (ITU-T/ITU-R/ETSI/IETF), official technical reports and model cards only.
  Every new factual claim gets a link; add new sources to `content/reading.md`.
- Content rubric per theory day: plain-language intro, at least one equation or diagram, one live figure (```viz```)
  where it helps, one worked example, an "On the device" note for technology weeks.
- The user works on Windows: give PowerShell commands (`py -m venv .venv`, `$env:SPEECHLAB_TARGET="solutions"`).
- Tests: `pytest tests/test_app.py tests/test_content.py` and `SPEECHLAB_TARGET=solutions pytest tests/exercises`;
  Android core: `tools/java-test-shim/run.sh`. Run them before every commit.
- Work on a branch with small commits; mark anything you could not verify (e.g. Android builds) as "not verified".
- Lessons from building v1: docs/RETROSPECTIVE.md
