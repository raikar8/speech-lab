# Retrospective: how Speech Lab was built with Claude, and how to build the next one better

*Written 29 Nov 2026, from the conversation that built the app and this repository's commit history.*

Speech Lab ended up large and deep:

* 26 weeks and 130 theory sections;
* 102 live figures and 26 labs;
* 54 exercises;
* 220 questions;
* two Android capstones;
* a real-model notebook.

This review is about the **process**: where the time went, what caused rework, and what a seasoned AI engineer would
have done differently with Claude. Responsibility is shared. Where Claude made the mistake, this document says so.

---

## 1. What happened (from the commit log, 28 Nov 2026)

| Commit | Size | What it tells us |
|---|---|---|
| **v1**: 20-week course app with labs, exercises and an Android capstone | 254 files, +18,074 | Everything in one commit, straight to `main` |
| **Restructure to 26 weeks**: DSP toolkit, phonetics, hearing aids, ITU-T measurement, speech coding, beyond transcription; fact-check fixes | **251 files changed**, +10,543 / −3,922 | Nearly a full rewrite, **one hour after v1** |
| Depth pass on the **44 thinnest** theory sections | 18 files, +1,212 | v1 content was uneven, and nothing measured that |
| Capstone 2 (neural noise suppressor), design bank, notebooks | 35 files, +3,418 | New scope |
| Deepen the **5 thinnest** sections, again | 4 files | A second depth pass |
| Notebook on MS-SNSD; README fix | small | |

The big restructure came from a gap list. After v1 was pushed, Claude listed what was missing: a DSP week, phonetics,
speech coding, automotive and telephony acoustics, listening tests, hearing aids, robustness, real models, a design
bank and a second capstone. You answered "all of it, and check everything thoroughly". All of those topics could
have been chosen **before** writing 20 weeks of content.

**State today:**
* There is **no CI workflow** and **no `CLAUDE.md`**, and every commit went to `main`.
* The README's commands are written for bash, although you work on Windows.
* The Android projects were compiled only against stand-in libraries, and the MediaPipe version was never confirmed.
  The first real Android Studio build will be the real test, and it is yours to run.

---

## 2. What you did well (keep doing this)

1. **You reused a proven structure.** "Just like ML Interview Prep" let Claude start from a working app: plan,
   theory, labs, exercises, spaced repetition and a mock interview. Reuse is the biggest speed-up available.
2. **A clear audience.** "For people who don't know these technologies" set the tone: first principles, evolution
   stories, figures you can listen to.
3. **Domain direction only you could give.** Emphasis on real-time and embedded constraints, cascaded vs end-to-end
   speech LLMs citing only good papers, and an Android capstone you test yourself. This is where your expertise
   made the course better than a generic one.
4. **You insisted on a thorough check**, which triggered the fact-check pass.
5. **You test on hardware yourself.** Claude can't run an Android phone. You planning to do it is what makes the
   capstone real.

---

## 3. What not to do next time

| Don't | Why it hurt here | Do instead |
|---|---|---|
| **Approve the syllabus after building it** | 20 → 26 weeks rewrote 251 files an hour after v1 | Ask for the gap analysis *before* any code: "Here is the syllabus. What would a senior speech scientist add, cut or reorder?" Freeze it, then build |
| **"All of it" in one batch** | Fact-check, restructure, new content, new capstone and notebooks all landed together. That is too much to review in one go | Split into milestones with a review stop after each: syllabus → one week end-to-end → the remaining weeks → capstones |
| **Leave the quality bar undefined** | Two separate "depth passes" were needed for thin sections | Define a content rubric up front (minimum length, one worked example, one figure, one "on the device" note, citations) and **enforce it with a test** |
| **Fact-check at the end, by the writer** | Errors were fixed late; the same author reviewed its own text | Use an independent reviewer (a fresh Claude session or subagent) per milestone, checking claims against the cited sources |
| **Accept unverifiable "done"** | The Android code was compiled against stand-ins, and a library version was unconfirmed | Mark such items "not verified" in the README (this was done), and make *your* first build a scheduled milestone, with Claude on hand to fix errors |
| **Skip CI because "it's just a study app"** | Nothing stops a future edit from breaking a page or an exercise | Add a GitHub Actions workflow on `windows-latest` running the same pytest suite |

---

## 4. How an expert would run this project with Claude

1. **Spec and syllabus session (no code).** Claude interviews you and drafts `docs/SPEC.md`: audience, outcomes, the
   week list, the content rubric, the definition of done and what's out of scope. Ask for the gap analysis here,
   then freeze the syllabus.
2. **Rules in `CLAUDE.md`** (Claude Code reads it automatically; in claude.ai, put the same text in Project
   instructions). Include the rubric, the "cite peer-reviewed or official sources only" rule, Windows-first
   commands, test commands and the repository layout.
3. **A shared engine, not copy-paste.** ML-Lab, Speech Lab and Agent Lab share about 80% of their code: planner,
   spaced repetition, progress, theory renderer, exercises runner, papers page. Extract it once into a template or
   package. Then a new course is content only, and a bug fix reaches all three apps.
4. **Vertical slice first.** Build week 1 completely (theory, figures, lab, exercises, questions) and review it in
   the browser. Then generate the other weeks against the same rubric, in batches, with the reviewer after each.
5. **Content as tested data.** Week files already have a strict format. Add tests for the rubric: section length,
   at least one figure or diagram per day, citations present and in the reading list, questions with answers.
6. **One branch and PR per milestone, with CI as the gate**, plus a version tag when a milestone ships.
7. **Hardware in the loop.** For the Android capstone, plan two short sessions in **Claude Code on your laptop**,
   with Android Studio and your phone connected. Claude can then read real Gradle errors and logcat and fix them in
   minutes. The cloud sandbox can't do this.

---

## 5. Concrete next steps for this repo

1. Add a `CLAUDE.md` (a starter is included in this commit).
2. Add `.github/workflows/tests.yml` running `pytest tests/test_app.py tests/test_content.py` and the exercises with
   `SPEECHLAB_TARGET=solutions` on `windows-latest`.
3. Add PowerShell equivalents to the README commands (`$env:SPEECHLAB_TARGET="solutions"; pytest tests/exercises`).
4. Build the Android app once in Android Studio. Confirm or fix the MediaPipe version, then remove the "not
   verified" notes.
5. Tag `v1.0.0`.

## 6. A first-message template for your next course app

```text
Goal: a <N>-week course on <topic> for <audience>, in the style of <existing repo>, ending in <capstone / job role>.
Non-negotiables: cite peer-reviewed or official sources only · Windows-first commands · every rule enforced by a test.
Content rubric per day: <length, worked example, figure, on-device note, citations>.
Process: (1) interview me, draft SPEC.md + syllabus + gap analysis — stop for my approval; (2) build week 1 end-to-end —
stop for review; (3) batch the rest with an independent fact-check per batch; one PR per milestone, CI must pass.
```
