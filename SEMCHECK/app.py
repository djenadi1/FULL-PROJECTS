"""semcheck app: an authorship consistency checker for typed text.

Paste a text and see which paragraph doesn't match the writing style of the rest.

Run with:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import spacy
import streamlit as st
import torch
from spacy.lang.en.stop_words import STOP_WORDS

import textstyle

MODELS = Path(__file__).parent / "models" / "semcheck"            # made by notebooks 00 and 01
DEBERTA = Path(__file__).parent / "models" / "deberta_small"      # made by notebooks/02_deberta.ipynb


@st.cache_resource
def load_models():
    """Load spaCy, the style spaces, the kept words, the style transformer and the paragraph scorer once."""
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])      # Claude added
    nlp.add_pipe("sentencizer")
    spaces = joblib.load(MODELS / "style_spaces.joblib")                               # Claude added
    kept_words = set(json.loads((MODELS / "kept_words.json").read_text()))             # Claude added
    vocabulary = json.loads((MODELS / "vocabulary.json").read_text())
    transformer = textstyle.StyleTransformer(len(vocabulary))
    transformer.load_state_dict(torch.load(MODELS / "style_transformer.pt", map_location="cpu"))
    scorer = joblib.load(MODELS / "paragraph_scorer.joblib")
    return nlp, spaces, kept_words, vocabulary, transformer, scorer


@st.cache_resource
def load_deberta():
    """Load DeBERTa and the paragraph scorer that uses it (made by 02_deberta.ipynb) once."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(DEBERTA)
    model = AutoModelForSequenceClassification.from_pretrained(DEBERTA, dtype=torch.float32)
    scorer = joblib.load(DEBERTA / "paragraph_scorer.joblib")
    return tokenizer, model, scorer


st.title("semcheck: authorship consistency checker")
st.write("Was this typed text written by one person? semcheck compares every paragraph with the rest of the "
         "text, looking only at how it is written (grammar words, punctuation, sentence building), never at what "
         "it is about. You get a ranking of which paragraph to check first, and a FLAG when one clearly doesn't "
         "match the writer's style. A FLAG means it should be looked at more closely, not proof of anything.")

# each kind of writing has its own thresholds (set on validation writers of that kind)
KINDS = {"Essays, blog posts and other everyday writing": "blogs", "Books and long literary texts": "books", "News articles": "news"}
kind_name = st.selectbox("Kind of writing", list(KINDS))
level = st.radio("Sensitivity", ["strict", "medium", "sensitive"], index=1, horizontal=True,
                 help="How many texts by one writer may be flagged by mistake: strict 2%, medium 5%, sensitive 10% "
                      "(set on validation writers of the chosen kind).")
use_deberta = False
if (DEBERTA / "model.safetensors").exists():      # the weights are not on GitHub, only on the training PC
    use_deberta = st.checkbox("Also use DeBERTa (slower, it reads the real words: spellings, favourite phrases)")
text = st.text_area("Paste the text here (paragraphs separated by an empty line), at least 4 paragraphs", height=300)

if text.strip():
    paragraphs = []
    for paragraph in text.split("\n\n"):
        if len(paragraph.split()) >= 15:         # skip titles and very short lines
            paragraphs.append(" ".join(paragraph.split()))
    if len(paragraphs) < 4:
        st.warning("The text needs at least 4 paragraphs of 15 words or more, separated by an empty line.")
        st.stop()

    nlp, spaces, kept_words, vocabulary, transformer, scorer = load_models()

    # the style transformer reads every paragraph as topic-free tokens
    tokens = []
    for sentences in textstyle.topic_free_sentences(nlp, paragraphs, set(STOP_WORDS)):
        paragraph_tokens = []
        for sentence_tokens, _ in sentences:
            paragraph_tokens += sentence_tokens
        tokens.append(paragraph_tokens)
    vectors = textstyle.style_vectors(transformer, tokens, vocabulary)

    # phrasing, grammar and style numbers of every paragraph
    masked = []
    style = []
    for paragraph in paragraphs:
        masked.append(textstyle.mask_content_words(paragraph, kept_words))
        style.append(textstyle.style_numbers(paragraph))
    phrasing = spaces["phrasing"].transform(masked)                                    # Claude added: learned style space
    grammar = spaces["grammar"].transform(textstyle.grammar_tags(nlp, paragraphs))     # Claude added: grammar
    style = scorer["style_scaler"].transform(np.array(style))

    features = textstyle.paragraph_features(vectors, phrasing, grammar, style)
    if use_deberta:
        # DeBERTa: the average chance that a paragraph is by another writer than each of the others
        tokenizer, deberta, scorer = load_deberta()
        with st.spinner("DeBERTa is reading every pair of paragraphs..."):
            change = textstyle.deberta_odd_one_out(deberta, tokenizer, paragraphs)
        features = textstyle.add_deberta(features, change)
    scores = scorer["model"].predict_proba(features)[:, 1]
    threshold = scorer["thresholds"][KINDS[kind_name]][level]

    # ranking: the paragraph that fits the writer's style least comes first
    table = pd.DataFrame({"paragraph": [f"paragraph {i + 1}" for i in range(len(paragraphs))],
                          "score": scores.round(2),
                          "starts with": [p[:60] + "..." for p in paragraphs]})
    for i, name in enumerate(textstyle.PARAGRAPH_FEATURE_NAMES):
        table[name] = features[:, 4 + i].round(3)       # each comparison minus the text's average
    if use_deberta:
        table["deberta (chance of another writer)"] = change.round(2)
    table = table.sort_values("score", ascending=False)
    first = table.iloc[0]

    if first["score"] >= threshold:
        st.error(f"FLAG: {first['paragraph']} doesn't match the writing style of the other paragraphs "
                 f"(score {first['score']:.2f}, flag from {threshold:.2f}).")
    else:
        st.success(f"NO FLAG: the paragraphs read like one writer (highest score {first['score']:.2f}, "
                   f"flag from {threshold:.2f}).")
    st.subheader(f"Check first: {first['paragraph']}")
    st.write("Every paragraph, least consistent first. The comparison columns are relative to the text's average: "
             "below 0 means less similar than usual (for style numbers: above 0 means further away).")
    st.dataframe(table, hide_index=True)
