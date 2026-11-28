import numpy as np
import pandas as pd
import streamlit as st

from speechprep import dsp
from speechprep import evaluation as E
from speechprep import signals as S
from speechprep.figs.base import noise, play, utterance
from speechprep.figures import render
from speechprep.ui import lab_intro

lab_intro(18, "Quality lab: metrics & listening tests",
          "Be your own listening panel. The **mini ACR test** plays processed versions of a few sentences in random "
          "order; you rate each 1–5 (with one trapping question, as in ITU-T P.808). Your ratings become a MOS with a "
          "95 % confidence interval per condition, next to what the objective metrics say about the same files. The "
          "**WER calculator** normalises text, computes corpus WER with a bootstrap CI and runs a paired test between "
          "two systems on your own transcripts.",
          [("Conditions", "clean, noisy (5 dB babble), Wiener-enhanced, a 3.5 kHz low-pass anchor."),
           ("Rating scale", "ACR: 5 excellent, 4 good, 3 fair, 2 poor, 1 bad."),
           ("Normalise text", "lower-case, punctuation, contractions, number words → digits, fillers removed.")],
          ["Rate all 13 clips honestly, then compare your MOS ranking with STOI/SI-SDR. Do they agree on the "
           "enhanced clip?",
           "Look at the CI widths with only 3 sentences and 1 listener — then imagine 24 listeners.",
           "WER tab: paste the same 20 references with two systems' outputs and see whether a 0.5 % difference is "
           "significant."])

COND = ["clean", "noisy 5 dB", "Wiener-enhanced", "anchor 3.5 kHz"]


@st.cache_data(show_spinner=False)
def make_stimuli():
    import scipy.signal as sps
    stim = {}
    for i in range(3):
        x, _, _ = utterance(3.0, 20 + i, 110 + 40 * i)
        x = E.normalize_active_level(np.r_[np.zeros(4000), x], -26)
        y, _ = S.mix_at_snr(x, noise("babble", len(x), 5 + i), 5)
        e = dsp.enhance(y, "wiener", noise_frames=25)
        lp = sps.sosfiltfilt(sps.butter(8, 3500, fs=16000, output="sos"), x)
        for c, s in zip(COND, [x, y, e, lp]):
            stim[(c, i)] = s
    return stim


t1, t2, t3 = st.tabs(["Mini ACR listening test", "WER calculator", "Test-design figures"])
with t1:
    stim = make_stimuli()
    ss = st.session_state
    if "acr-order" not in ss:
        keys = list(stim)
        rng = np.random.default_rng()
        order = [keys[i] for i in rng.permutation(len(keys))]
        order.insert(len(order) // 2, ("TRAP", 0))
        ss["acr-order"], ss["acr-ratings"], ss["acr-i"] = order, {}, 0
    order = ss["acr-order"]
    i = ss["acr-i"]
    if i < len(order):
        st.progress(i / len(order), text=f"Clip {i + 1} of {len(order)}")
        key = order[i]
        if key[0] == "TRAP":
            st.warning("Attention check: please rate this clip **2 (poor)** whatever you hear.")
            play(stim[("clean", 0)])
        else:
            play(stim[key])
        r = st.radio("Your rating", [5, 4, 3, 2, 1], index=None, horizontal=True,
                     format_func=lambda v: {5: "5 excellent", 4: "4 good", 3: "3 fair", 2: "2 poor", 1: "1 bad"}[v],
                     key=f"acr-r-{i}")
        if st.button("Next", disabled=r is None, key=f"acr-next-{i}"):
            ss["acr-ratings"][key] = r
            ss["acr-i"] = i + 1
            st.rerun()
    else:
        trap_ok = ss["acr-ratings"].get(("TRAP", 0)) == 2
        (st.success if trap_ok else st.error)("Attention check passed." if trap_ok else
                                              "Attention check failed — in a P.808 test these ratings would be "
                                              "discarded.")
        rows = []
        for c in COND:
            vals = [ss["acr-ratings"][(c, j)] for j in range(3) if (c, j) in ss["acr-ratings"]]
            m, hw = E.mos_ci(vals)
            refs = [stim[("clean", j)] for j in range(3)]
            q = [E.quality_report(refs[j], stim[(c, j)]) for j in range(3)]
            row = {"condition": c, "your MOS": round(m, 2), "95 % CI ±": None if np.isnan(hw) else round(hw, 2)}
            for k in q[0]:
                row[k] = round(float(np.mean([qq[k] for qq in q])), 2)
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("With one listener and three sentences the CIs are huge — that is the point. Note where the "
                   "metrics and your ears disagree (often on the enhanced condition).")
        if st.button("Start again"):
            for k in ("acr-order", "acr-ratings", "acr-i"):
                ss.pop(k, None)
            st.rerun()

with t2:
    st.markdown("One utterance per line. References and both hypothesis lists must have the same number of lines.")
    ex_ref = "\n".join(["turn on the air conditioning", "call mum on her mobile", "navigate to twenty five main street",
                        "what's the weather tomorrow", "play my driving playlist", "set the temperature to 21 degrees",
                        "read my last message", "find the nearest charging station"])
    ex_a = "\n".join(["turn on the air conditioner", "call mom on her mobile", "navigate to 25 main street",
                      "what is the weather tomorrow", "play my driving play list", "set the temperature to 21 degrees",
                      "read my last messages", "find the nearest charging station"])
    ex_b = "\n".join(["turn on the air conditioning", "call mom on her mobile", "navigate to 25 main street",
                      "what's the weather tomorrow", "play my driving playlist", "set temperature to 21 degrees",
                      "read my last message", "find the nearest charging station"])
    c1, c2, c3 = st.columns(3)
    ref = c1.text_area("References", ex_ref, height=220)
    hyp_a = c2.text_area("System A", ex_a, height=220)
    hyp_b = c3.text_area("System B", ex_b, height=220)
    norm = st.toggle("Normalise text before scoring", True)
    R, A, B = [t.strip().splitlines() for t in (ref, hyp_a, hyp_b)]
    if not (len(R) == len(A) == len(B)) or not R:
        st.error(f"Line counts differ: {len(R)} / {len(A)} / {len(B)}.")
    else:
        ra, rb = E.wer_report(R, A, norm), E.wer_report(R, B, norm)
        c1, c2 = st.columns(2)
        for col, name, r in [(c1, "A", ra), (c2, "B", rb)]:
            col.metric(f"WER {name}", f"{100 * r.wer:.1f} %",
                       help=f"S={r.sub} D={r.dele} I={r.ins} over {r.n_words} words")
            col.caption(f"bootstrap 95 % CI {100 * r.ci[0]:.1f} – {100 * r.ci[1]:.1f} %")
        d, (lo, hi), p = E.paired_bootstrap(ra.per_utt_errors, rb.per_utt_errors, ra.per_utt_words)
        st.info(f"B − A = {100 * d:+.1f} % absolute; paired bootstrap 95 % CI [{100 * lo:+.1f}, {100 * hi:+.1f}]; "
                f"one-sided p ≈ {p:.3f}. With 8 utterances almost nothing is significant.")
        if norm:
            with st.expander("Normalised text"):
                st.write(pd.DataFrame({"ref": [E.normalize_text(x) for x in R], "A": [E.normalize_text(x) for x in A],
                                       "B": [E.normalize_text(x) for x in B]}))

with t3:
    render("qual_mushra")
    render("qual_mos_ci")
    render("qual_wer_ci")
