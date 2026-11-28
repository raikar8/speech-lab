import pandas as pd
import streamlit as st

from speechprep.glossary import TERMS
from speechprep.ui import go_theory

st.title("Glossary")
st.markdown(f"{len(TERMS)} terms in plain language, each linked to the week that explains it. Search, or browse by week.")
c1, c2 = st.columns([2, 1])
q = c1.text_input("Search", placeholder="e.g. hangover, RVQ, look-ahead")
wk = c2.selectbox("Week", ["all"] + list(range(1, 21)))
rows = [{"Term": t, "Meaning": d, "Week": w} for t, (d, w) in TERMS.items()
        if (not q or q.lower() in (t + " " + d).lower()) and (wk == "all" or w == wk)]
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=560)
if rows:
    pick = st.selectbox("Open the theory for", [r["Term"] for r in rows])
    if st.button("Go", icon=":material/menu_book:"):
        go_theory(TERMS[pick][1])
