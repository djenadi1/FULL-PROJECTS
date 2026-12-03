"""semcheck app: an authorship consistency checker for typed text.

Paste a text and see which paragraph doesn't match the writing style of the rest.
The analysis itself is in semcheck_core.py.

Run with:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

import semcheck_core as core

st.title("semcheck: authorship consistency checker")
st.write("Was this typed text written by one person? semcheck compares every paragraph with the rest of the "
         "text, looking only at how it is written (grammar words, punctuation, sentence building), never at what "
         "it is about. You get a ranking of which paragraph to check first, and a FLAG when one clearly doesn't "
         "match the writer's style. A FLAG means it should be looked at more closely, not proof of anything.")
st.warning("**Not a tool to accuse anyone.** semcheck only measures how consistent the writing style is. A FLAG is "
           "never proof that someone copied, cheated or used AI, and it must never be used on its own to suspect, "
           "judge or punish a person.", icon="⚠️")

kind_name = st.selectbox("Kind of writing", list(core.KINDS))
kind = core.KINDS[kind_name]
level = st.radio("Sensitivity", list(core.LEVELS), index=1, horizontal=True,
                 help="How many texts by one writer may be flagged by mistake: strict 2%, medium 5%, sensitive 10% "
                      "(set on validation writers of the chosen kind).")
picked = st.selectbox("Model", [core.AUTOMATIC] + core.available_models(),
                      format_func=lambda m: core.NAMES.get(m, "Automatic (best for this kind of writing)"),
                      help="Automatic picks the model that found same-topic hidden paragraphs best for the chosen kind "
                           "of writing. semcheck Lite only looks at style (grammar words, punctuation). semcheck Plus "
                           "and Pro also read the real words (spellings, favourite phrases): better, but slower.")
if picked == core.AUTOMATIC:
    st.caption(f"Automatic: using **{core.NAMES[core.automatic_choice(kind)]}** for {kind_name.lower()}.")
st.caption("semcheck Plus and Pro are fine-tuned from Microsoft's DeBERTa-v3 language model.")
text = st.text_area("Paste the text here (paragraphs separated by an empty line), at least 4 paragraphs", height=300)

if text.strip():
    try:
        with st.spinner("Comparing every paragraph with the rest of the text..."):
            result = core.analyze(text, kind, level, picked)
    except ValueError as error:
        st.warning(str(error))
        st.stop()

    checked = [p for p in result["paragraphs"] if p["checked"]]
    table = pd.DataFrame([{"paragraph": f"paragraph {p['number']}", "score": round(p["score"], 3),
                           "starts with": p["text"][:60] + "...", **p["comparisons"]} for p in checked])
    table = table.iloc[sorted(range(len(checked)), key=lambda i: checked[i]["rank"])]    # least consistent first
    first = f"paragraph {result['check_first']}"

    if result["flag"]:
        st.error(f"FLAG: {first} doesn't match the writing style of the other paragraphs "
                 f"(score {result['top_score']:.3f}, flag from {result['threshold']:.2f}).")
    else:
        st.success(f"NO FLAG: the paragraphs read like one writer (highest score {result['top_score']:.3f}, "
                   f"flag from {result['threshold']:.2f}).")
    st.subheader(f"Check first: {first}")
    st.write("Every paragraph, least consistent first. The comparison columns are relative to the text's average: "
             "below 0 means less similar than usual (for style numbers: above 0 means further away).")
    st.dataframe(table, hide_index=True)
