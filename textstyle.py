"""Shared by the notebooks and the app: masking, grammar tags, style numbers, the odd-one-out
comparison and topic-free paragraphs."""
import re

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from torch.nn.utils.rnn import pad_sequence

MAX_TOKENS = 128      # longest paragraph the transformer reads


def mask_content_words(text, kept_words):
    """Replace every letter and digit of words that are not in kept_words with *, so only the
    phrasing is left, not the topic: "Shares of Boeing rose" -> "****** of ****** ****"."""
    words = []
    for word in text.split():
        if word.lower().strip(".,;:!?\"'()") in kept_words:
            words.append(word)
        else:
            masked = ""
            for letter in word:
                if letter.isalnum():
                    masked += "*"
                else:
                    masked += letter
            words.append(masked)
    return " ".join(words)


def grammar_tags(nlp, texts, n_process=1):
    """Claude added: the part-of-speech tag of every word, from spaCy: "The firm said" -> "DT NN VBD"."""
    tags = []
    for doc in nlp.pipe(texts, batch_size=50, n_process=n_process):
        tag_list = []
        for token in doc:
            tag_list.append(token.tag_)
        tags.append(" ".join(tag_list))
    return tags


def style_numbers(text):
    """Simple writing habits: sentence length, word length and punctuation."""
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    words = text.split()
    n_sentences = max(1, len(sentences))
    n_words = max(1, len(words))
    long_words = 0
    capitals = 0
    for word in words:
        if len(word) > 6:
            long_words += 1
        if word[0].isupper():
            capitals += 1
    return [
        n_words / n_sentences,          # words per sentence
        long_words / n_words,           # share of long words
        capitals / n_words,             # share of words starting with a capital
        text.count(",") / n_sentences,  # commas per sentence
        text.count(";") / n_sentences,
        text.count(":") / n_sentences,
        text.count('"') / n_sentences,
        text.count("(") / n_sentences,
    ]


def odd_one_out(vectors):
    """For every paragraph of a text: cosine similarity to the average of the text's other paragraphs."""
    vectors = normalize(vectors)
    total = vectors.sum(axis=0)
    similarities = []
    for i in range(len(vectors)):
        others = (total - vectors[i]) / (len(vectors) - 1)
        similarities.append(cosine_similarity([vectors[i]], [others])[0, 0])
    return np.array(similarities)


def style_distance(numbers):
    """For every paragraph: distance of its (scaled) style numbers to the average of the other paragraphs."""
    total = numbers.sum(axis=0)
    distances = []
    for i in range(len(numbers)):
        others = (total - numbers[i]) / (len(numbers) - 1)
        distances.append(np.linalg.norm(numbers[i] - others))
    return np.array(distances)


# ---------------------------------------------------------------- paragraphs and the style transformer

def topic_free_sentences(nlp, texts, grammar_words, n_process=1):
    """Every text as a list of sentences; every sentence as (tokens, text). The tokens have no topic:
    grammar words and punctuation stay, every other word becomes "#".
    "However, shares rose 5%." -> ["however", ",", "#", "#", "#", "#", "."]
    nlp needs spaCy's "sentencizer" to split the sentences."""
    result = []
    for doc in nlp.pipe(texts, batch_size=50, n_process=n_process):
        sentences = []
        for sentence in doc.sents:
            tokens = []
            for token in sentence:
                if token.is_space:
                    continue
                if token.lower_ in grammar_words:
                    tokens.append(token.lower_)
                elif token.is_punct:
                    tokens.append(token.text)
                else:
                    tokens.append("#")
            sentences.append((tokens, sentence.text))
        result.append(sentences)
    return result


def make_paragraphs(sentences, size=50):
    """Join sentences into paragraphs of at least `size` words (about 50 to 80 words).
    Returns a list of (tokens, text). Leftover sentences at the end that are too short are dropped."""
    paragraphs = []
    tokens, texts = [], []
    words = 0
    for sentence_tokens, sentence_text in sentences:
        tokens = tokens + sentence_tokens
        texts.append(sentence_text)
        words += len(sentence_text.split())
        if words >= size:
            paragraphs.append((tokens[:MAX_TOKENS], " ".join(texts)))
            tokens, texts = [], []
            words = 0
    return paragraphs


def token_ids(token_lists, vocabulary):
    """Turn lists of tokens into one padded tensor of numbers (0 = padding, 1 = unknown token)."""
    rows = []
    for tokens in token_lists:
        ids = []
        for token in tokens[:MAX_TOKENS]:
            ids.append(vocabulary.get(token, 1))
        rows.append(torch.tensor(ids))
    return pad_sequence(rows, batch_first=True)
