"""Shared by the notebooks and the app: masking and style numbers."""
import re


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
