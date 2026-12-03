# semcheck: an authorship consistency checker for typed text

Was this text written by one person, or is one paragraph by someone else? semcheck compares every
paragraph of a typed text with the rest of the same text and ranks them from least to most
consistent. It looks only at *how* a paragraph is written (grammar words, punctuation, sentence
building), never at *what* it is about, and gives a FLAG when one paragraph clearly doesn't match
the writer's style.

> [!IMPORTANT]
> **semcheck is not a tool to criminalise or suspect anyone.** It only measures how consistent the
> writing style of a text is. A colour or a FLAG is never proof that someone copied, cheated or used
> AI, and it must never be used on its own to accuse, judge or punish a person. Style changes for
> many innocent reasons (quotes, editing, writing in a second language, a different day), and the
> models make mistakes: by design about 2 to 10% of texts by a single writer get marked anyway.

**Live app:** [semcheck-djenadi.streamlit.app](https://semcheck-djenadi.streamlit.app/) (paste a text with at least 4 paragraphs)

A FLAG means "look at this paragraph more closely". It is not proof of anything: people write
differently on a bad day, under time pressure or after an editor.

> [!IMPORTANT]
> **Overnight run done (3 December 2026).** DeBERTa-v3-base trained on topic-matched pairs beats
> DeBERTa-small on every topic-free test (see [Overnight run](#overnight-run)). On PAN 2024's
> validation part the best mix (base + large + topic rule) scores **82.6** (best team: 90.3), see
> [PAN 2024](#pan-2024-notebook-06). The main semcheck model and the live app don't change.

## Folders

```
SEMCHECK/
├── README.md
├── app.py                  Streamlit app
├── semcheck_core.py        the analysis behind the app
├── textstyle.py            shared code for the notebooks and the app
├── requirements.txt        packages for the app (CPU torch, for Streamlit Cloud)
├── requirements-train.txt  packages for the notebooks
├── data_source.txt         where the data comes from
├── notebooks/              run them in order, from inside this folder
│   ├── 00_data_preparation.ipynb
│   ├── 01_model_train_eval.ipynb
│   ├── 02_deberta.ipynb
│   ├── 03_deberta_no_topic.ipynb
│   ├── 04_report.ipynb     the visual report (pictures only)
│   ├── 05_personal_tests.ipynb
│   ├── 06_pan_2024.ipynb
│   ├── 07_luar_eval.py     LUAR against our models
│   ├── 08_deberta_base_combiner.ipynb
│   ├── 09_best_model.py    writes models/best_model.json
│   └── 10_whole_family.py  a real novel by 12 writers
├── models/
│   ├── semcheck/           the main model, used by the app
│   ├── deberta_small/      DeBERTa-small (weights not on GitHub, 550 MB) + its paragraph scorer
│   ├── deberta_base/       DeBERTa-base from the overnight run (not on GitHub) + its paragraph scorer
│   ├── best_model.json     the app's "Automatic" choice per kind of writing
│   └── deberta_pan_*/      DeBERTa-base and -large trained further on PAN (not on GitHub)
├── personal_tests/         my own test texts, one planted paragraph each (+ answers.json)
├── results/                test results of every notebook (json)
├── plots/                  pictures (report_*.png are in the visual report)
├── logs/                   logs of the long runs (not on GitHub)
└── data/                   downloaded and prepared data (not on GitHub)
```

| Notebook | What it does |
|---|---|
| `00_data_preparation.ipynb` | downloads the news, books and blogs, splits the writers, hides the topic, builds the phrasing and grammar style spaces |
| `01_model_train_eval.ipynb` | topic-free paragraphs, trains the style transformer, trains it on PAN 2024, trains the paragraph scorer, sets the thresholds, tests |
| `02_deberta.ipynb` | fine-tunes DeBERTa-small on pairs of paragraphs, adds it to the paragraph scorer, tests it next to the main model |
| `03_deberta_no_topic.ipynb` | removes duplicates, builds topic-matched pairs, checks that topic can't leak, baseline, then the **overnight run**: DeBERTa-v3-base with R-Drop |
| `04_report.ipynb` | reads `results/*.json` and draws the pictures of the visual report below (nothing is trained) |
| `05_personal_tests.ipynb` | runs the three personal test texts through the main model, DeBERTa and both together |
| `06_pan_2024.ipynb` | tries to get close to the best PAN 2024 teams: base and large trained on PAN, one model per level, topic rule, whole text. Best: **82.6** on PAN validation |
| `07_luar_eval.py` | scores LUAR (a public authorship model) on the same tests |
| `08_deberta_base_combiner.ipynb` | the combiner (paragraph scorer) of notebook 02, made for DeBERTa-base, so the app can use it |
| `09_best_model.py` | ranks the app's models per kind of writing on the same-topic test, for the "Automatic" choice |
| `10_whole_family.py` | plants a paragraph from one writer of *The Whole Family* (1908, 12 writers) into another writer's chapter |

## Visual report

Every score is **out of 100**. On the "detection score" charts the dashed line at 50 is a **coin
flip**: a bar there means the model is only guessing, a bar at 100 means it is always right. The
details and exact numbers come in the sections after this one.

**1. Does it find the paragraph written by someone else?** Test texts by writers the models never
saw. Adding DeBERTa almost always finds it, and it is usually the first paragraph the app tells you
to check.

![hidden paragraph](plots/report_hidden_paragraph.png)

**2. In practice: out of 100 texts** (app on "medium"). Red: texts by one writer that get a FLAG by
mistake. Green: texts with a paragraph by someone else that get caught.

![flags](plots/report_flags.png)

**3. The honest test: same topic.** The other writer's paragraph is now about the same topic as the
text, so noticing a topic change doesn't help. Scores drop, most of all on news: part of the high
scores in chart 1 came from topic, not style.

![same topic](plots/report_same_topic.png)

**4. PAN 2024 competition.** Real Reddit texts, the official competition score. "hard" keeps the same
topic when the writer changes. Grey: the best team in the competition, with much bigger models.

![PAN 2024](plots/report_pan.png)

**5. Cleaning the training data (for the overnight run).** Can a model that only knows the topic
guess the answer? We want **50** (no leak). The old training pairs leaked (red); the new ones don't
(green, inside the allowed band).

![leak check](plots/report_leak.png)

**6. The score to beat overnight.** One pair of paragraphs on the same topic: "same writer or not?".
The hardest version of the question. Grey (topic only) stays at 50, so every point above it is
style. The overnight DeBERTa-base beat it: 81 on all pairs (small: 74), see
[Overnight run](#overnight-run).

![baseline](plots/report_baseline.png)

**7. The overnight run.** DeBERTa-base (orange), trained overnight on topic-matched pairs, against
DeBERTa-small (green) on the two tests where topic can't help. Higher everywhere, news the most.

![overnight run](plots/report_overnight.png)

## Personal tests

Three texts I made myself, each with **one paragraph that doesn't belong** (`personal_tests/`, the
answers are in `answers.json`). The table shows where that paragraph lands in the ranking:
**1st = the first paragraph the app tells you to check** (best possible). Lite and Plus come from
notebook 05; Pro is the app's Automatic choice.

| What is different | Lite | Plus word model alone | Plus | **Pro (Automatic)** |
|---|---|---|---|---|
| paragraph 5 is written by **another person** (same topic, same formal tone) | 2nd of 5 | **1st of 5** | **1st of 5** | **1st of 5** |
| paragraph 6 **drops the Oxford comma**, the rest of the essay uses it | 4th of 8 | **1st of 8** | 2nd of 8 | 4th of 8 |
| paragraph 2 is the **writer's own paragraph, reworded** | 7th of 7 (last) | 6th of 7 | 5th of 7 | 6th of 7 |

* **No colour on any of the three**: every score stays under 0.01, the orange line is about 0.45.
  Ranking first is not enough: the app shows no colour unless the score crosses the line.
* **Another person**: Plus and Pro rank it first, but the word model gives it only an 8% chance of
  another writer (2 to 4% for the other paragraphs). Same topic and the same polished essay tone,
  short (190 words), and only a few clues: one missing Oxford comma, "Technology impact",
  "technology progress". This is the hardest kind of case for the models, not the easiest.
* **Oxford comma**: only the Plus word model alone puts it first, and even there only at a 2% chance
  of another writer. Pro is trained on topic-matched pairs, where writers differ in many ways at
  once, so one punctuation habit is too little for it. The whole essay is one writer with one habit
  flipped, so to the models it reads like one writer.
* **Reworded**: nothing finds it. It is the same person with the same habits, so in a way the models
  are right: the style did not change.

## Main result

The model was trained on about 8,700 writers (blogs, books and news, see `data_source.txt`) and
tested on writers it never saw. A test text is one text with up to 8 paragraphs; in half of them one
paragraph is swapped for a paragraph by another writer of the same kind.

> [!TIP]
> **How to read the scores in this README.** Every score is out of 100.
>
> * **Detection score**: show the model one text with a hidden paragraph and one clean text; how
>   often does it give the first one the higher score? **50 = coin flip, 100 = always right.**
>   (In the notebooks this is called AUROC, written from 0.5 to 1.0.)
> * **PAN score**: the official score of the PAN 2024 competition (macro F1), so we can compare
>   with the teams there. 100 = every writer change found and no false alarms.
> * **Ranked first** (%): how often the hidden paragraph is the first one the app tells you to
>   check. Guessing gets about 17% (1 in 6).
>
> Rough guide for detection scores: 50 coin flip, 60 weak, 70 OK, 80 good, 90+ very good.

| Test writers | Detection score | Hidden paragraph ranked first | Without the style transformer (score / ranked first) |
|---|---|---|---|
| blogs (everyday writing) | 94 | 82% | 91 / 69% |
| books | 92 | 69% | 91 / 70% |
| news | 75 | 40% | 76 / 38% |

Each kind of writing has its own FLAG thresholds; at **medium**, 4% of clean blog texts
are flagged and 42% of blog texts with a hidden paragraph are caught (all levels in
`notebooks/01_model_train_eval.ipynb`).

**PAN 2024** ([pan.webis.de](https://pan.webis.de/)) is a research competition on exactly this
task: real Reddit texts by 2 to 4 writers, with a label for every place where the writer changes.

| PAN score (out of 100) | easy | medium | hard (same topic) |
|---|---|---|---|
| semcheck (validation set) | 73 | 79 | 62 |
| best team in the competition (test set) | 99 | 89 | about 86 |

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
4. In the app, pick the model (see [Model choice in the app](#model-choice-in-the-app)). The
   DeBERTa models only show up where their weights are, so not on the live app.

| Detection score (test writers) | main model | main model + DeBERTa |
|---|---|---|
| blogs | 94 | 99 |
| books | 92 | 99 |
| news | 75 | 99 |

**But a lot of this is topic.** In these test texts the hidden paragraph comes from a random other
writer, so it is usually about another topic too, and DeBERTa can see topics. When the hidden
paragraph is instead the other writer's paragraph **closest in topic** to the text:

| Same-topic test (detection score) | main model | DeBERTa alone | main model + DeBERTa |
|---|---|---|---|
| blogs | 84 | 82 | **90** |
| books | 85 | 83 | **90** |
| news | 59 | **78** | 77 |

| PAN score (validation) | easy | medium | hard |
|---|---|---|---|
| main model | 73 | 79 | 62 |
| DeBERTa-small alone | 81 | 83 | 72 |
| together | **84** | **84** | **72** |

So DeBERTa still adds real style information (PAN hard 62 to 72), but news mostly improved
because DeBERTa noticed different companies. All numbers: `results/02_deberta.json`.

## Removing topic (notebook 03)

To train DeBERTa on style only, `03_deberta_no_topic.ipynb` prepares new training pairs:

1. **Duplicates removed.** 29,960 paragraphs appeared more than once (copied quizzes, chain posts),
   18,787 of them by several writers. All copies are removed (419,837 paragraphs left).
2. **Topic detector.** A pretrained sentence model (all-MiniLM-L6-v2) gives every paragraph a
   topic vector. It is not trained on our data.
3. **Topic-matched pairs.** "Same writer" and "two writers" pairs get exactly the same mix of topic
   similarity, so topic says nothing about the answer. The matching is done separately inside every
   kind of writing (blogs, books, news) and every PAN level. PAN easy is left out (there the topic
   changes together with the writer, on purpose).
4. **Leak check.** Can a model that only knows the topic tell "same writer" from "two writers"?
   Here we **want 50 (a coin flip)**: then topic gives nothing away.

| Pairs | topic only (similarity) | topic only (full topic vectors) | |
|---|---|---|---|
| old random pairs (notebook 02) | 67 | 68 | leaks |
| topic-matched pairs | **51** | 51 | no leak |
| PAN medium + hard, matched | **50** | 57 | no leak |

Per part (topic similarity, train / check): blogs 50 / 50, books 50 / 53, news 51 / 53, PAN medium
49 / 49, PAN hard 50 / 50. The notebook stops if any part is more than 5 points away from 50 (worst
now: under 3). The first version matched all pairs at once and the books pairs alone still leaked
(64); matching per kind of writing fixed it.

5. **Baseline.** The models we have, on topic-matched pairs (detection score, one pair at a time:
   "same writer or not?"):

| Test pairs | topic only (should be 50) | main model | DeBERTa-small alone | together |
|---|---|---|---|---|
| validation writers | 51 | 66 | **74** | **74** |
| blogs | 50 | 69 | **77** | **77** |
| books | 53 | 63 | **70** | **70** |
| news | 53 | 51 | **65** | 63 |
| PAN medium + hard | 50 | 76 | **84** | **84** |

Books dropped from 76 to 70 for DeBERTa once the books topic leak was gone, so part of that score
was topic. These are lower than the tables above on purpose: one pair of paragraphs on the same
topic is the hardest version of the question. All numbers: `results/03_no_topic.json`.

## Overnight run

The training part of `03_deberta_no_topic.ipynb`, run from 02:39 to 05:14 on an RTX 3080:

| | First run (notebook 02) | Overnight run (notebook 03) |
|---|---|---|
| model | DeBERTa-v3-small | **DeBERTa-v3-base** (about 1.3x bigger) |
| training pairs | random pairs (topic leaks: 67, should be 50) | **topic-matched**, per kind of writing |
| duplicates | kept | **removed** |
| PAN | easy, medium and hard | **medium and hard only** |
| regularization | none | **R-Drop** (every batch read twice, both answers must agree) |
| pair order | A, B | **A, B and B, A** |
| epochs | 3 | **5** (best: epoch 3) |
| batch | 16 | 8 (16 doesn't fit in 10 GB with R-Drop) |

Before training a 10 minute smoke test ran every step on a few pairs. Training stops by itself and
writes `logs/VRAM_SPILL.flag` when the GPU memory is full (on Windows the memory then quietly
spills into the normal RAM and training gets 10-50x slower).

**Results** (DeBERTa alone, same tests for both models):

| Test (detection score) | DeBERTa-small | DeBERTa-base (overnight) |
|---|---|---|
| topic-matched pairs, all | 74 | **81** |
| topic-matched pairs, blogs | 77 | **82** |
| topic-matched pairs, books | 70 | **78** |
| topic-matched pairs, news | 65 | **81** |
| topic-matched pairs, PAN medium + hard | 84 | **85** |
| same-topic test, blogs | 81 | **87** |
| same-topic test, books | 84 | **88** |
| same-topic test, news | 78 | **82** |

| PAN score (validation, threshold per level) | easy | medium | hard |
|---|---|---|---|
| DeBERTa-small | 82 | 83 | 72 |
| DeBERTa-base (overnight) | 80 | 83 | 72 |

So base learned **style** much better (every topic-free test went up, news the most: 65 to 81), but
on PAN it only ties small: it never saw PAN easy and only the topic-matched part of medium and hard.
All numbers: `results/03_overnight.json`.

## PAN 2024 (notebook 06)

`06_pan_2024.ipynb` tries to get close to the best teams. Scores are macro F1 (the competition's
score) on PAN's **validation part**, which no model trained on. The threshold for "writer change"
is chosen per level on the 10% check part of PAN's train texts. PAN's real test set was never
released, so the best teams' scores are on that test set.

| PAN 2024 validation | easy | medium | hard | average |
|---|---|---|---|---|
| DeBERTa-small (notebook 02) | 82.4 | 83.1 | 72.1 | 79.2 |
| DeBERTa-base (overnight, notebook 03) | 79.8 | 82.9 | 72.2 | 78.3 |
| DeBERTa-base + 1 epoch on all PAN pairs | 85.3 | 84.3 | 73.1 | 80.9 |
| DeBERTa-v3-large, 1 epoch on all PAN pairs | 85.4 | 84.6 | 71.6 | 80.5 |
| base + PAN, one specialist per level | 85.3 | 84.7 | **74.5** | 81.5 |
| same, loss weighted by topic similarity (cosine) | 85.3 | 84.4 | **74.9** | 81.5 |
| base + large together (average of both chances) | 88.2 | 84.6 | 73.8 | 82.2 |
| **base + large together + topic rule** | **89.2** | **84.7** | 73.8 | **82.6** |
| DeBERTa-base + PAN + whole text | 87.0 | 84.3 | 73.2 | 81.5 |
| fosu-stu (1st at PAN 2024, test set) | 98.7 | 88.7 | 83.4 | 90.3 |
| nycu-nlp (PAN 2024, test set) | 96.4 | 85.7 | 86.3 | 89.5 |

* **Easy and medium are close** to the top teams (medium is 4 points behind the winner, 1 behind
  nycu-nlp). Easy gains most from mixing base and large and from the topic rule.
* **Hard stays the gap** (about 74 against 83 to 86). The specialist for hard helped most (+1.4).
  Only 1% of hard pairs are longer than the 256 tokens DeBERTa reads, so cutting the text is not
  the reason.
* **Cosine-weighted loss**: every training pair counts `1 + 2 x` the topic similarity (MiniLM
  cosine) of its two paragraphs, so same-topic pairs count up to 3 times more. Hard +0.4, medium
  -0.3: within the noise of one run. PAN medium and hard are already mostly one topic per text, so
  the weights barely differ between pairs.
* **The topic rule** (two paragraphs on very different topics are probably by different writers)
  helps easy (+1), where writers also change topic, and does nothing on hard.
* **Whole text** (a logistic regression on every paragraph against every other one) helps easy
  (+1.7) and not medium or hard.
* **Large** stopped after 1 epoch because the GPU memory was full (the VRAM stop flag worked). The
  model of epoch 1 is saved, and `textstyle.train_deberta` now frees that memory after every test.
* The winner used LLaMA-3-8B, about 20 times bigger than DeBERTa-large; that doesn't fit in 10 GB.

## A real novel by 12 writers (10_whole_family.py)

*The Whole Family* (1908) is one novel where each of the 12 chapters is by a different writer
(William Dean Howells, Henry James, Mary E. Wilkins Freeman and nine others). I took 7 paragraphs
of one chapter, put a paragraph from another writer's chapter in between, and checked which
paragraph semcheck puts first. Every third text has no planted paragraph. Henry James was one of
the training writers, so here are the numbers **without him** (77 texts with a planted paragraph,
44 one-writer texts, books thresholds):

| | Lite | Plus | **Pro** |
|---|---|---|---|
| planted paragraph ranked 1st (chance 12%) | 42% | 44% | **48%** |
| planted paragraph in the top 2 | 61% | 64% | **68%** |
| planted paragraph coloured | 19% | 19% | 14% |
| one-writer texts with any colour (false alarms) | 14% | 7% | **2%** |

* **About 4 times better than chance** at pointing to the right paragraph, on writers who all write
  the same story, with the same characters, in the same years.
* **Colours are rare**: the lines are set so that one-writer texts almost never get a colour, so most
  planted paragraphs are ranked first but stay green. With Henry James included, Pro ranks the planted
  paragraph 1st in 55%.

## Model choice in the app

The app has a **Model** menu with the three semcheck models:

| Option | What it uses |
|---|---|
| **Automatic** (default) | the best semcheck model for the chosen kind of writing (below), if it is installed |
| **semcheck Lite** | the main model: grammar words, punctuation, style numbers. The fastest |
| **semcheck Plus** | Lite + a word model fine-tuned from DeBERTa-v3-small (notebook 02), with its combiner |
| **semcheck Pro** | Lite + a word model fine-tuned from DeBERTa-v3-base on topic-matched pairs (overnight run, notebook 03), with the combiner of notebook 08 |

semcheck Plus and Pro are fine-tuned from Microsoft's
[DeBERTa-v3](https://huggingface.co/microsoft/deberta-v3-base) (MIT licence); the training data,
the topic-matched pairs, the combiners and the thresholds are semcheck's own.

`08_deberta_base_combiner.ipynb` made the combiner for DeBERTa-base exactly like notebook 02 did for
small (trained on the 20% "scorer" writers DeBERTa never read, same thresholds, same test texts).

| Test writers | Lite | Plus | Pro |
|---|---|---|---|
| Random other writer, detection score (blogs / books / news) | 94 / 92 / 75 | **99 / 99 / 99** | 97 / 98 / 94 |
| Random other writer, hidden paragraph ranked first | 82 / 69 / 40% | **95 / 92 / 94%** | 87 / 90 / 82% |
| **Same topic**, detection score (blogs / books / news) | 85 / 85 / 59 | 90 / 91 / 77 | **92 / 94 / 81** |
| **Same topic**, hidden paragraph ranked first | 58 / 57 / 24% | 73 / 68 / 52% | **78 / 78 / 55%** |

* **Plus wins when the hidden paragraph is about another topic**: it learned to use topic changes
  (notebook 02 trained on pairs from different texts). **Pro wins when the topic is the same**: it
  was trained on topic-matched pairs, so it has to read the style.
* **Automatic picks by the same-topic test**, because a real copied paragraph is usually about the
  same topic as the text around it (a random-topic paragraph is easy to spot without any model).
  `09_best_model.py` ranks the models per kind of writing and writes `models/best_model.json`:
  semcheck Pro for all three kinds now. If that model isn't installed (like on the live app),
  Automatic takes the next one that is, down to Lite.
* On **news** semcheck Pro ranks the hidden paragraph first less often (55%) than its word model
  alone (71%): the main model's comparisons are weak on news (59) and pull it down a little.
* Fixed in the app: the ranking was sorted on scores rounded to 2 decimals, so when every score was
  below 0.005 they all tied at 0.00 and paragraph 1 always came first. It now sorts on the exact
  scores (with 3 decimals shown).

## Against LUAR (another authorship model)

[LUAR-MUD](https://huggingface.co/rrivera1849/LUAR-MUD) is a public authorship model: it gives every
text a style vector, trained on millions of Reddit comments. Two paragraphs with distant vectors
are probably by different writers. It was used as it is (no training on our data). Its token limit
(512) and thresholds were chosen on the PAN check part.

| Test | LUAR | semcheck Plus word model | **semcheck Pro word model** |
|---|---|---|---|
| PAN 2024 validation, easy (F1) | 78.3 | 82.4 | **85.3** (+ PAN training) |
| PAN 2024 validation, medium (F1) | 67.2 | 83.1 | **84.7** (+ PAN training) |
| PAN 2024 validation, hard (F1) | 59.9 | 72.1 | **74.9** (+ PAN training) |
| Same-topic test, blogs (AUROC) | 85.9 | 80.9 | **86.9** |
| Same-topic test, books (AUROC) | 78.1 | 83.7 | **88.4** |
| Same-topic test, news (AUROC) | 69.2 | 78.0 | **81.5** |
| Same-topic, hidden paragraph ranked first (blogs / books / news) | 72 / 51 / 32% | 72 / 70 / 62% | **78 / 79 / 66%** |

* Ours wins every test. LUAR is closest on **blogs** (short, informal, like the Reddit comments it
  learned from) and falls far behind on **news** and PAN medium and hard.
* Even the Plus word model, never trained on PAN easy, beats LUAR there.
* LUAR compares two style vectors made separately; the semcheck word models read both paragraphs together, so it
  can compare them word by word. That is likely most of the difference.

Script: `notebooks/07_luar_eval.py` (run from `notebooks/`, needs `pip install einops`) (results in `results/07_luar.json`, log in `logs/07_luar.log`).

## Experiments (main model)

Overnight, every idea from the research was tried with the same data and tests (hidden paragraph
ranked first on our test texts, and PAN 2024 hard). The main model is the best one: placeholder
tokens, random masking and PAN training.

| Version | Ranked first: our texts | Ranked first: hidden paragraph from a similar writer | PAN hard score |
|---|---|---|---|
| placeholder tokens (`#` for topic words) | 77% | 68% | 58 |
| grammar tags instead of `#` | 78% | 67% | 55 |
| grammar words + tags ("mixed") | 78% | 66% | 57 |
| placeholder + random masking | 77% | 69% | 57 |
| **placeholder + random masking + PAN training** | 77% | 68% | **63** |
| mixed + random masking + PAN training | 78% | 68% | 61 |
| bigger transformer (6 layers) + PAN training | 78% | 68% | 63, 3x slower |

* **Harder training** on batches of writers with a similar style never improved the validation
  score, so it is not used.
* **Similarity to the paragraph before and after** and the **type-token ratio** added less than one
  point.

## What didn't work

* **Sentence embeddings for meaning** (sentence-transformers): high scores on news, but every
  journalist covers their own companies, so they mostly detected the *topic*. (Notebook 03 now uses
  exactly this as its topic detector.)
* **A pretrained style model** (AnnaWegmann/Style-Embedding): detection score 67, much worse than the simple
  features.
* **Training on one kind of writing**: news-only models fell to a detection score of about 60 on Jane Austen.
* **AuthBench** (153,825 authors): its English texts are mostly 12 to 93 words, too short to show a
  style.
* **Comparing whole texts** instead of paragraphs: worked well (detection score 96) but needs several texts by
  the same person; checking one text is the more useful question, so only the paragraph model is
  kept.

## Limitations

* **Paraphrases.** A paragraph that rewrites the writer's own text keeps its structure and slips
  through: in the hard personal test it is ranked 5th to 7th of 7 by every model.
* **Small habits in polished text.** A single changed habit (the Oxford comma) or a different
  writer with the same topic and tone stays far under the orange line. Lite ranks those planted
  paragraphs only 2nd of 5 and 4th of 8, Pro 1st of 5 and 4th of 8. Only the Plus word model alone
  puts both first, and with low scores.
* **No FLAG on short polished essays.** Even when the ranking is right, the scores stay under the
  flag thresholds, which were set on longer texts.
* **Short paragraphs.** Below about 40 words there is too little to compare.
* **News** is hard for the main model (detection score 75): edited, uniform writing.

## Next steps

* **PAN hard**: combine the hard specialist with large, or train large longer with less memory.
* **News combiner**: on news, use DeBERTa-base alone or give the main model's comparisons less weight.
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
03, 06, 08), the DeBERTa functions in `textstyle.py` and the model choice in the app.
