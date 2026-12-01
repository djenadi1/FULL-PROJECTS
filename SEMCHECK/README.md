# semcheck: an authorship consistency checker for typed text

Was this text written by one person, or is one paragraph by someone else? semcheck compares every
paragraph of a typed text with the rest of the same text and ranks them from least to most
consistent. It looks only at *how* a paragraph is written (grammar words, punctuation, sentence
building), never at *what* it is about, and gives a FLAG when one paragraph clearly doesn't match
the writer's style.

**Live app:** [semcheck-djenadi.streamlit.app](https://semcheck-djenadi.streamlit.app/) (paste a text with at least 4 paragraphs)

A FLAG means "look at this paragraph more closely". It is not proof of anything: people write
differently on a bad day, under time pressure or after an editor.

> **Work in progress.** semcheck is still being improved. Next step: a pretrained language model
> like the best teams at PAN 2024 used (see [Next steps](#next-steps)).

## Main result

The model was trained on about 8,700 writers (blogs, books and news, see `data_source.txt`) and
tested on writers it never saw. A test text is one text with up to 8 paragraphs; in half of them one
paragraph is swapped for a paragraph by another writer of the same kind.

| Test writers | Finding the hidden paragraph (AUROC) | Hidden paragraph ranked first to check | Without the style transformer |
|---|---|---|---|
| blogs (everyday writing) | 0.94 | 82% | 0.91 / 69% |
| books | 0.92 | 69% | 0.91 / 70% |
| news | 0.75 | 40% | 0.76 / 38% |

AUROC is 0.5 for guessing and 1.0 for perfect. Guessing ranks the hidden paragraph first about 1 in
6 times. Each kind of writing has its own FLAG thresholds; at **medium**, 4% of clean blog texts
are flagged and 42% of blog texts with a hidden paragraph are caught (all levels in
`01_model_train_eval.ipynb`).

**PAN 2024** ([pan.webis.de](https://pan.webis.de/)) is a research competition on exactly this
task: real Reddit texts by 2 to 4 writers, with a label for every place where the writer changes.

| PAN 2024 (macro F1) | easy | medium | hard (same topic) |
|---|---|---|---|
| semcheck (validation set) | 0.73 | 0.79 | 0.62 |
| best team in the competition (test set) | 0.99 | 0.89 | about 0.86 |

The best teams fine-tuned large pretrained language models that read the whole text, topic
included; on "easy" the writer change almost always comes with a topic change. semcheck is a small
model trained from scratch that never sees the topic.

![training](plots/training.png)

## How it works

1. **Topic-free tokens.** Grammar words (spaCy's list: the, of, which, however, therefore,
   although ...) and punctuation stay, every other word becomes `#`:
   "However, shares rose 5%." becomes "however , # # # # ."
2. **Style transformer.** A small transformer (`nn.TransformerEncoder`, 4 layers) reads these
   tokens; every token looks at every other one, so habits like ", and" or a sentence starting with
   "however ," are seen in context. It is trained so that paragraphs by the same writer get similar
   vectors (`SupConLoss` from pytorch-metric-learning), with 15% of the grammar words randomly
   hidden as well.
3. **Real writer changes.** It is then trained further on PAN 2024's train part: neighbouring
   paragraphs by the same writer close together, a writer change far apart.
4. **More comparisons.** Phrasing (character groups of the masked text) and grammar (spaCy tags),
   each in a learned style space (`TruncatedSVD` + `LinearDiscriminantAnalysis`), and simple style
   numbers (sentence length, punctuation).
5. **Odd one out.** Every paragraph is compared with the average of the text's other paragraphs, and
   a logistic regression turns the comparisons into one score per paragraph.

## Experiments

Overnight, every idea from the research was tried with the same data and tests (hidden paragraph
ranked first on our test texts, and PAN 2024 hard). The model above is the best one: placeholder
tokens, random masking and PAN training.

| Version | Our texts | Hidden paragraph from a similar writer | PAN hard F1 |
|---|---|---|---|
| placeholder tokens (`#` for topic words) | 77% | 68% | 0.58 |
| grammar tags instead of `#` | 78% | 67% | 0.55 |
| grammar words + tags ("mixed") | 78% | 66% | 0.57 |
| placeholder + random masking | 77% | 69% | 0.57 |
| **placeholder + random masking + PAN training** | 77% | 68% | **0.63** |
| mixed + random masking + PAN training | 78% | 68% | 0.61 |
| bigger transformer (6 layers) + PAN training | 78% | 68% | 0.63, 3x slower |

* **Harder training** on batches of writers with a similar style never improved the validation
  score, so it is not used.
* **Similarity to the paragraph before and after** and the **type-token ratio** added less than one
  point.

## What didn't work

* **Sentence embeddings for meaning** (sentence-transformers): high scores on news, but every
  journalist covers their own companies, so they mostly detected the *topic*.
* **A pretrained style model** (AnnaWegmann/Style-Embedding): 0.67, much worse than the simple
  features.
* **Training on one kind of writing**: news-only models fell to about 0.6 on Jane Austen.
* **AuthBench** (153,825 authors): its English texts are mostly 12 to 93 words, too short to show a
  style.
* **Comparing whole texts** instead of paragraphs: worked well (0.96) but needs several texts by
  the same person; checking one text is the more useful question, so only the paragraph model is
  kept.

## Limitations

* **Paraphrases.** A paragraph that rewrites the writer's own text keeps its structure and slips
  through: a reworded blog paragraph was ranked last of 7.
* **Small habits in polished text.** In two essays with a planted paragraph (one by another
  person, one with British spellings and no Oxford comma) the planted paragraph was ranked 2nd of 5
  and 4th of 8. A careful reader spots it from single words and spellings, which the model hides
  on purpose.
* **Short paragraphs.** Below about 40 words there is too little to compare.
* **News** is hard for it (AUROC 0.75): edited, uniform writing.

## Next steps

* **A pretrained language model.** The best teams at PAN 2024 fine-tuned large pretrained models
  (RoBERTa, DeBERTa) on pairs of paragraphs. The plan is to fine-tune DeBERTa-v3 the same way, but
  train it on pairs where the topic gives nothing away (same writer on different topics, different
  writers on the same topic), so it learns style while still seeing real words: spellings like
  "toward" against "towards", favourite phrases and word choice, which the current model hides.
* **Habit checks.** Simple counts that flag a paragraph breaking the text's own habits: comma
  before "and" in lists, British against American spelling, contractions.

## Files

| File | What it does |
|---|---|
| `00_data_preparation.ipynb` | downloads the news, books and blogs, splits the writers, hides the topic, builds the phrasing and grammar style spaces |
| `01_model_train_eval.ipynb` | topic-free paragraphs, trains the style transformer, trains it on PAN 2024, trains the paragraph scorer, sets the thresholds, tests |
| `textstyle.py` | masking, grammar tags, style numbers, the odd-one-out comparison and the style transformer, used by the notebooks and the app |
| `app.py` | Streamlit app: paste a text, choose the kind of writing, get a check-first ranking and FLAG / NO FLAG |
| `models/` | the style spaces, kept words, style transformer, vocabulary and paragraph scorer used by the app |
| `requirements.txt` | packages for the app (CPU torch, for Streamlit Cloud) |
| `requirements-train.txt` | packages for the notebooks |

Run the notebooks in order on a machine with a GPU (`pip install -r requirements-train.txt`), then start
the app with `streamlit run app.py` (the app alone only needs `pip install -r requirements.txt`).

## Credits

Written by Mohammed Djenadi, including the idea of a transformer that reads only grammar words and
punctuation. Claude (Anthropic) added the kept-word list used by most writers, the spaCy grammar
features and the learned style spaces (SVD + LDA); these parts are marked `# Claude added` in the
code.
