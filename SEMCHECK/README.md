# semcheck: an authorship consistency checker for typed text

Was this text written by one person, or is one paragraph by someone else? semcheck compares every
paragraph of a typed text with the rest of the same text and ranks them from least to most
consistent. It looks only at *how* a paragraph is written (grammar words, punctuation, sentence
building), never at *what* it is about, and gives a FLAG when one paragraph clearly doesn't match
the writer's style.

**Live app:** [semcheck-djenadi.streamlit.app](https://semcheck-djenadi.streamlit.app/) (paste a text with at least 4 paragraphs)

A FLAG means "look at this paragraph more closely". It is not proof of anything: people write
differently on a bad day, under time pressure or after an editor.

> [!IMPORTANT]
> **Work in progress: an overnight training run is planned.**
>
> A new DeBERTa model will be trained overnight with new settings and techniques (see
> [Overnight run](#overnight-run-planned)). The DeBERTa results below are from the first, small
> run and will be updated after it. The main semcheck model and the live app don't change.

## Folders

```
SEMCHECK/
├── README.md
├── app.py                  Streamlit app
├── textstyle.py            shared code for the notebooks and the app
├── requirements.txt        packages for the app (CPU torch, for Streamlit Cloud)
├── requirements-train.txt  packages for the notebooks
├── data_source.txt         where the data comes from
├── notebooks/              run them in order, from inside this folder
│   ├── 00_data_preparation.ipynb
│   ├── 01_model_train_eval.ipynb
│   ├── 02_deberta.ipynb
│   └── 03_deberta_no_topic.ipynb
├── models/
│   ├── semcheck/           the main model, used by the app
│   └── deberta_small/      DeBERTa-small (weights not on GitHub, 550 MB) + its paragraph scorer
├── results/                test results of every notebook (json)
├── plots/
├── logs/                   logs of the long runs (not on GitHub)
└── data/                   downloaded and prepared data (not on GitHub)
```

| Notebook | What it does |
|---|---|
| `00_data_preparation.ipynb` | downloads the news, books and blogs, splits the writers, hides the topic, builds the phrasing and grammar style spaces |
| `01_model_train_eval.ipynb` | topic-free paragraphs, trains the style transformer, trains it on PAN 2024, trains the paragraph scorer, sets the thresholds, tests |
| `02_deberta.ipynb` | fine-tunes DeBERTa-small on pairs of paragraphs, adds it to the paragraph scorer, tests it next to the main model |
| `03_deberta_no_topic.ipynb` | removes duplicates, builds topic-matched pairs, checks that topic can't leak, baseline of the models so far. **Training part: overnight run, planned** |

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
`notebooks/01_model_train_eval.ipynb`).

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

## DeBERTa (notebook 02, optional)

The main model is kept as it is. `02_deberta.ipynb` adds a pretrained language model next to it,
like the best teams at PAN 2024:

1. **DeBERTa-v3-small** (pretrained by Microsoft) reads two paragraphs together, real words
   included, and gives the chance that they are by two different writers. Unlike the style
   transformer it sees spellings ("toward" / "towards"), favourite phrases and word choice.
2. It is fine-tuned (3 epochs) on pairs: the same writer in two *different* texts, two writers of
   the same kind of writing, and PAN 2024's neighbouring paragraphs.
3. For every paragraph: the average chance that it is by another writer than each of the other
   paragraphs. A new logistic regression (the "combiner") uses the 10 comparisons of the main model
   plus these 2 from DeBERTa. It is trained on 20% of the train writers that DeBERTa never read.
   The two models don't talk to each other: the combiner only learns how much to trust each one.
4. In the app, tick "Also use DeBERTa". It only shows up when the DeBERTa weights are in
   `models/deberta_small/`, so not on the live app.

| Hidden paragraph AUROC (test writers) | main model | main model + DeBERTa |
|---|---|---|
| blogs | 0.944 | 0.987 |
| books | 0.917 | 0.987 |
| news | 0.749 | 0.988 |

**But a lot of this is topic.** In these test texts the hidden paragraph comes from a random other
writer, so it is usually about another topic too, and DeBERTa can see topics. When the hidden
paragraph is instead the other writer's paragraph **closest in topic** to the text:

| Same-topic test (AUROC) | main model | DeBERTa alone | main model + DeBERTa |
|---|---|---|---|
| blogs | 0.845 | 0.816 | **0.895** |
| books | 0.849 | 0.830 | **0.905** |
| news | 0.589 | 0.780 | **0.770** |

| PAN 2024 (macro F1, validation) | easy | medium | hard |
|---|---|---|---|
| main model | 0.729 | 0.789 | 0.622 |
| DeBERTa-small alone | 0.814 | 0.832 | 0.721 |
| together | **0.835** | **0.837** | **0.722** |

So DeBERTa still adds real style information (PAN hard 0.62 to 0.72), but news mostly improved
because DeBERTa noticed different companies. All numbers: `results/02_deberta.json`.

## Removing topic (notebook 03)

To train DeBERTa on style only, `03_deberta_no_topic.ipynb` prepares new training pairs:

1. **Duplicates removed.** 29,960 paragraphs appeared more than once (copied quizzes, chain posts),
   18,787 of them by several writers. All copies are removed (419,837 paragraphs left).
2. **Topic detector.** A pretrained sentence model (all-MiniLM-L6-v2) gives every paragraph a
   topic vector. It is not trained on our data.
3. **Topic-matched pairs.** "Same writer" and "two writers" pairs get exactly the same mix of topic
   similarity, so topic says nothing about the answer. PAN easy is left out (there the topic
   changes together with the writer, on purpose).
4. **Leak check.** Can topic alone guess the label? 0.5 means no:

| Pairs | topic similarity AUROC | full topic vectors AUROC |
|---|---|---|
| old random pairs (notebook 02) | 0.673 (leak) | 0.678 (leak) |
| topic-matched pairs | **0.496** | 0.521 |
| PAN medium + hard, matched | **0.497** | 0.572 |

5. **Baseline.** The models we have, on topic-matched pairs (AUROC, one pair at a time):

| Test pairs | topic only | main model | DeBERTa-small alone | together |
|---|---|---|---|---|
| validation writers | 0.496 | 0.649 | **0.747** | 0.746 |
| blogs | 0.468 | 0.679 | **0.764** | 0.761 |
| books | 0.641 (still leaks) | 0.661 | **0.761** | 0.754 |
| news | 0.538 | 0.532 | **0.663** | 0.648 |
| PAN medium + hard | 0.497 | 0.748 | **0.839** | 0.839 |

The matching was done over all pairs at once, so the books pairs on their own still leak; the
overnight run matches each kind of writing separately. All numbers: `results/03_no_topic.json`.

## Overnight run (planned)

> [!IMPORTANT]
> **Not run yet.** The training part of `03_deberta_no_topic.ipynb` will be added and run
> overnight with these new settings and techniques:
>
> | | First run (notebook 02) | Overnight run (notebook 03) |
> |---|---|---|
> | model | DeBERTa-v3-small | **DeBERTa-v3-base** (about 1.3x bigger) |
> | training pairs | random pairs (topic leaks: 0.673) | **topic-matched**, per kind of writing |
> | duplicates | kept | **removed** |
> | PAN | easy, medium and hard | **medium and hard only** |
> | regularization | none | **R-Drop** (every batch read twice, both answers must agree) |
> | pair order | A, B | **A, B and B, A** |
> | epochs | 3 | **5** |
>
> Expected time on an RTX 3080: about 2.5 hours. It has to beat the baseline above, mainly on
> **PAN hard** (0.72) and the **same-topic test**, the two tests where topic can't help.

Ideas taken from the PAN 2024 overview (not copied): a single DeBERTa-v3 with R-Drop reached 0.826
on PAN hard, swapping pair order as data augmentation, and adding stylometric information to the
model's input.

## Experiments (main model)

Overnight, every idea from the research was tried with the same data and tests (hidden paragraph
ranked first on our test texts, and PAN 2024 hard). The main model is the best one: placeholder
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
  journalist covers their own companies, so they mostly detected the *topic*. (Notebook 03 now uses
  exactly this as its topic detector.)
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
  and 4th of 8. A careful reader spots it from single words and spellings, which the main model
  hides on purpose (DeBERTa does see them).
* **Short paragraphs.** Below about 40 words there is too little to compare.
* **News** is hard for the main model (AUROC 0.75): edited, uniform writing.

## Next steps

* **Overnight run** with DeBERTa-v3-base on topic-matched pairs (see above).
* If base clearly beats small: try **DeBERTa-v3-large**.
* **Habit checks.** Simple counts that flag a paragraph breaking the text's own habits: comma
  before "and" in lists, British against American spelling, contractions.

## How to run

```
pip install -r requirements-train.txt
cd notebooks
jupyter notebook
```

Run the notebooks in order on a machine with a GPU (02 and 03 are optional). Then, from the main
folder, start the app with `streamlit run app.py` (the app alone only needs
`pip install -r requirements.txt`).

## Credits

Written by Mohammed Djenadi, including the idea of a transformer that reads only grammar words and
punctuation, and of training DeBERTa on topic-matched pairs. Claude (Anthropic) added the kept-word
list used by most writers, the spaCy grammar features and the learned style spaces (SVD + LDA);
these parts are marked `# Claude added` in the code. Claude also wrote the DeBERTa notebooks (02,
03), the DeBERTa functions in `textstyle.py` and the DeBERTa option in the app.
