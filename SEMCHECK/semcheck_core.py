"""The analysis behind the Streamlit app (app.py):
split a text into paragraphs, compare every paragraph with the rest, score them with the chosen model."""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import torch

import textstyle

ROOT = Path(__file__).parent
# the models run on the GPU when there is one (much faster), else on the CPU (like on Streamlit Cloud)
# SEMCHECK_DEVICE can force one (for example "cpu" to test like on Streamlit Cloud)
DEVICE = os.environ.get("SEMCHECK_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
MODELS = ROOT / "models" / "semcheck"            # made by notebooks 00 and 01
# the semcheck models: id -> folder of its word model (None: style only). Plus and Pro are fine-tuned from
# Microsoft's DeBERTa-v3 (small and base); their weights are not on GitHub, so they only show up where they exist
CHOICES = {
    "lite": None,                                    # notebooks 00 and 01: the style transformer + style numbers
    "plus": ROOT / "models" / "deberta_small",       # notebook 02
    "pro": ROOT / "models" / "deberta_base",         # notebooks 03 and 08 (topic-matched training)
}
NAMES = {"lite": "semcheck Lite", "plus": "semcheck Plus", "pro": "semcheck Pro"}
ABOUT = {"lite": "writing style only (grammar words, punctuation): the fastest",
         "plus": "also reads the real words: spellings, favourite phrases",
         "pro": "the biggest, trained to ignore topic: best on same-topic texts"}
AUTOMATIC = "automatic"
# for "Automatic": the models ranked per kind of writing on the same-topic test (notebooks/09_best_model.py)
BEST_MODEL = ROOT / "models" / "best_model.json"
# each kind of writing has its own thresholds (set on validation writers of that kind)
KINDS = {"Essays, blog posts and other everyday writing": "blogs", "Books and long literary texts": "books",
         "News articles": "news"}
LEVELS = {"strict": "about 2% of texts by one writer get flagged by mistake",
          "medium": "about 5%", "sensitive": "about 10%"}
MIN_WORDS = 15          # shorter paragraphs (titles, one-liners) are skipped
MIN_PARAGRAPHS = 4


@lru_cache(maxsize=1)
def load_models():
    """spaCy, the style spaces, the kept words, the style transformer and the paragraph scorer (once)."""
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])      # Claude added
    nlp.add_pipe("sentencizer")
    spaces = joblib.load(MODELS / "style_spaces.joblib")                               # Claude added
    kept_words = set(json.loads((MODELS / "kept_words.json").read_text()))             # Claude added
    vocabulary = json.loads((MODELS / "vocabulary.json").read_text())
    transformer = textstyle.StyleTransformer(len(vocabulary))
    transformer.load_state_dict(torch.load(MODELS / "style_transformer.pt", map_location="cpu"))
    transformer.to(DEVICE)
    scorer = joblib.load(MODELS / "paragraph_scorer.joblib")
    return nlp, spaces, kept_words, vocabulary, transformer, scorer


@lru_cache(maxsize=2)
def load_deberta(folder):
    """A DeBERTa and the paragraph scorer made for it (in the same folder), once."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32).to(DEVICE).eval()
    scorer = joblib.load(folder / "paragraph_scorer.joblib")
    return tokenizer, model, scorer


def available(folder):
    """Lite is always there; Plus and Pro only when their weights and their paragraph scorer exist."""
    return folder is None or ((folder / "model.safetensors").exists() and (folder / "paragraph_scorer.joblib").exists())


def available_models():
    """The ids of the models installed here."""
    return [model for model, folder in CHOICES.items() if available(folder)]


def automatic_choice(kind):
    """The best model for this kind of writing that exists here (best_model.json lists their ids, best first)."""
    ranking = json.loads(BEST_MODEL.read_text())[kind] if BEST_MODEL.exists() else []
    for model in ranking:
        if model in CHOICES and available(CHOICES[model]):
            return model
    return "lite"


def split_paragraphs(text):
    """Every block between empty lines, and whether it is long enough to be checked."""
    blocks = [" ".join(block.split()) for block in re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n"))]
    blocks = [block for block in blocks if block]
    return [(block, len(block.split()) >= MIN_WORDS) for block in blocks]


def check_request(text, kind="blogs", level="medium", model_name=AUTOMATIC):
    """The checks before the analysis: returns (the model id, the paragraphs to check), or raises ValueError."""
    if kind not in KINDS.values():
        raise ValueError(f"unknown kind of writing: {kind}")
    if level not in LEVELS:
        raise ValueError(f"unknown sensitivity: {level}")
    if model_name == AUTOMATIC:
        model_name = automatic_choice(kind)
    if model_name not in CHOICES or not available(CHOICES[model_name]):
        raise ValueError(f"model not available here: {model_name}")
    blocks = split_paragraphs(text)
    paragraphs = [block for block, checked in blocks if checked]
    if len(paragraphs) < MIN_PARAGRAPHS:
        raise ValueError(f"The text needs at least {MIN_PARAGRAPHS} paragraphs of {MIN_WORDS} words or more, "
                         f"separated by an empty line ({len(paragraphs)} of your {len(blocks)} are long enough).")
    return model_name, paragraphs


def analyze(text, kind="blogs", level="medium", model_name=AUTOMATIC):
    """Scores every paragraph: how likely it is by another writer than the rest of the text.
    Returns a dict (paragraphs in text order, the verdict, the model used), or raises ValueError."""
    from spacy.lang.en.stop_words import STOP_WORDS

    model_name, paragraphs = check_request(text, kind, level, model_name)
    blocks = split_paragraphs(text)
    nlp, spaces, kept_words, vocabulary, transformer, scorer = load_models()
    # the style transformer reads every paragraph as topic-free tokens
    tokens = []
    for sentences in textstyle.topic_free_sentences(nlp, paragraphs, set(STOP_WORDS)):
        paragraph_tokens = []
        for sentence_tokens, _ in sentences:
            paragraph_tokens += sentence_tokens
        tokens.append(paragraph_tokens)
    vectors = textstyle.style_vectors(transformer, tokens, vocabulary, device=DEVICE)
    # phrasing, grammar and style numbers of every paragraph
    masked = [textstyle.mask_content_words(paragraph, kept_words) for paragraph in paragraphs]
    style = scorer["style_scaler"].transform(np.array([textstyle.style_numbers(p) for p in paragraphs]))
    phrasing = spaces["phrasing"].transform(masked)                                    # Claude added: learned style space
    grammar = spaces["grammar"].transform(textstyle.grammar_tags(nlp, paragraphs))     # Claude added: grammar
    features = textstyle.paragraph_features(vectors, phrasing, grammar, style)

    change = None
    if CHOICES[model_name] is not None:
        # the word model (Plus, Pro): the average chance that a paragraph is by another writer than each of the others
        tokenizer, deberta, scorer = load_deberta(CHOICES[model_name])
        change = textstyle.deberta_odd_one_out(deberta, tokenizer, paragraphs, device=DEVICE)
        features = textstyle.add_deberta(features, change)
    scores = scorer["model"].predict_proba(features)[:, 1]
    threshold = float(scorer["thresholds"][kind][level])
    # highlight colours: red above the strict line (about 2% of one-writer texts flagged by mistake),
    # orange above the sensitive line (about 10%), green below it
    lines = {name: float(value) for name, value in scorer["thresholds"][kind].items()}

    def label(score):
        if score >= lines["strict"]:
            return "confident"
        if score >= lines["sensitive"]:
            return "suspected"
        return "original"

    # how much each paragraph stands out in this text: 0 = the most ordinary one, 1 = the most suspicious
    spread = scores.max() - scores.min()
    stands_out = (scores - scores.min()) / spread if spread > 0 else np.zeros(len(scores))
    order = np.argsort(-scores, kind="stable")       # exact scores: rounded ones can tie
    rank = np.empty(len(scores), dtype=int)
    rank[order] = np.arange(1, len(scores) + 1)

    result_paragraphs = []
    k = 0
    for block, checked in blocks:
        if not checked:
            result_paragraphs.append({"text": block, "checked": False})
            continue
        comparisons = {name: round(float(features[k, 4 + i]), 3)      # each comparison minus the text's average
                       for i, name in enumerate(textstyle.PARAGRAPH_FEATURE_NAMES)}
        if change is not None:
            comparisons["word model (chance of another writer)"] = round(float(change[k]), 3)
        result_paragraphs.append({"text": block, "checked": True, "number": k + 1, "score": float(scores[k]),
                                  "stands_out": round(float(stands_out[k]), 3), "rank": int(rank[k]),
                                  "flagged": bool(scores[k] >= threshold), "label": label(scores[k]),
                                  "comparisons": comparisons})
        k += 1
    top = int(order[0])
    return {"paragraphs": result_paragraphs, "flag": bool(scores.max() >= threshold), "check_first": top + 1,
            "top_score": float(scores.max()), "threshold": threshold, "lines": lines, "label": label(scores.max()),
            "model": model_name, "model_name": NAMES[model_name], "kind": kind,
            "level": level, "checked": len(paragraphs), "skipped": len(blocks) - len(paragraphs)}
