"""Shared by the notebooks and the app: masking, grammar tags, style numbers, the odd-one-out
comparison and the style transformer that reads paragraphs."""
import re

import numpy as np
import torch
import torch.nn as nn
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


class StyleTransformer(nn.Module):
    """Reads the topic-free tokens of a paragraph and gives one vector that describes how it is
    written. Every token can look at every other token, so habits like ", and" or a sentence
    starting with "however ," are seen in context."""

    def __init__(self, vocabulary_size, size=256, layers=4):
        super().__init__()
        self.tokens = nn.Embedding(vocabulary_size, size, padding_idx=0)
        self.positions = nn.Embedding(MAX_TOKENS, size)
        layer = nn.TransformerEncoderLayer(size, nhead=4, dim_feedforward=2 * size, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.output = nn.Linear(size, size)

    def forward(self, ids):
        """ids: [paragraphs, tokens] -> one style vector per paragraph."""
        real = ids != 0
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.tokens(ids) + self.positions(positions)
        x = self.encoder(x, src_key_padding_mask=~real)
        # average over the real tokens (not the padding)
        x = (x * real.unsqueeze(-1)).sum(dim=1) / real.sum(dim=1, keepdim=True)
        return self.output(x)


@torch.no_grad()
def style_vectors(model, token_lists, vocabulary, device="cpu", batch_size=256):
    """The style transformer's vector for every paragraph."""
    model.eval()
    vectors = []
    for start in range(0, len(token_lists), batch_size):
        ids = token_ids(token_lists[start:start + batch_size], vocabulary).to(device)
        vectors.append(model(ids).cpu())
    return torch.cat(vectors).numpy()


def paragraph_features(transformer, phrasing, grammar, style):
    """Comparisons for every paragraph of one text: the style transformer, phrasing, grammar and
    style numbers, each compared with the text's other paragraphs, plus the same minus the text
    average, plus whether the paragraph is the first or the last one (intro and conclusion are
    naturally written a bit differently)."""
    columns = np.column_stack([
        odd_one_out(transformer),
        odd_one_out(phrasing),
        odd_one_out(grammar),
        style_distance(style),
    ])
    relative = columns - columns.mean(axis=0)
    first = np.zeros(len(columns))
    first[0] = 1
    last = np.zeros(len(columns))
    last[-1] = 1
    return np.column_stack([columns, relative, first, last])


PARAGRAPH_FEATURE_NAMES = ["transformer", "phrasing", "grammar", "style numbers"]


# ---------------------------------------------------------------- DeBERTa

DEBERTA_MAX_TOKENS = 256      # longest pair of paragraphs DeBERTa reads


@torch.no_grad()
def deberta_change(model, tokenizer, first, second, device="cpu", batch_size=32):
    """For every pair (first[i], second[i]): the chance that DeBERTa says they are by two
    different writers. DeBERTa reads both paragraphs together, real words included."""
    model.eval()
    chances = []
    for start in range(0, len(first), batch_size):
        batch = tokenizer(first[start:start + batch_size], second[start:start + batch_size],
                          truncation=True, max_length=DEBERTA_MAX_TOKENS, padding=True, return_tensors="pt").to(device)
        logits = model(**batch).logits.float()
        chances.append(torch.softmax(logits, dim=1)[:, 1].cpu())
    return torch.cat(chances).numpy()


def deberta_odd_one_out(model, tokenizer, paragraphs, device="cpu"):
    """For every paragraph of a text: the average chance that it is by another writer than each
    of the other paragraphs. High = this paragraph doesn't fit the rest."""
    first, second = [], []
    for i in range(len(paragraphs)):
        for j in range(i + 1, len(paragraphs)):
            first.append(paragraphs[i])
            second.append(paragraphs[j])
    chances = deberta_change(model, tokenizer, first, second, device)

    table = np.zeros((len(paragraphs), len(paragraphs)))
    k = 0
    for i in range(len(paragraphs)):
        for j in range(i + 1, len(paragraphs)):
            table[i, j] = chances[k]
            table[j, i] = chances[k]
            k += 1
    return table.sum(axis=1) / (len(paragraphs) - 1)


def add_deberta(features, change):
    """The paragraph features plus DeBERTa's odd-one-out chance, and the same minus the text average."""
    return np.column_stack([features, change, change - change.mean()])
