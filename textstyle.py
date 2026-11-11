"""Shared by the notebooks and the app: masking, grammar tags, style numbers and the odd-one-out
comparison."""
import re

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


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
