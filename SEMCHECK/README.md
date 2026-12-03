# semcheck: an authorship consistency checker for typed text

Was this text written by one person, or is one paragraph by someone else? semcheck compares every
paragraph of a text with the rest of the same text and ranks them from least to most consistent.
It looks at *how* a paragraph is written (grammar words, punctuation, sentence building, word
habits), not at *what* it is about. A paragraph turns orange or red only when its score crosses a
line set on texts by one writer.

**Live app:** [semcheck-djenadi.streamlit.app](https://semcheck-djenadi.streamlit.app/) (paste a text with at least 4 paragraphs)

> [!IMPORTANT]
> **semcheck is not a tool to criminalise or suspect anyone.** It only measures how consistent the
> writing style of a text is. A colour is never proof that someone copied, cheated or used AI, and it
> must never be used on its own to accuse, judge or punish a person. Style changes for many innocent
> reasons (quotes, editing, a second language, a bad day), and by design about 2 to 10% of texts by
> a single writer get marked anyway.

All the tables, charts and experiments are in **[DETAILS.md](DETAILS.md)**.

## How it works

1. **Topic-free tokens.** Grammar words and punctuation stay, every other word becomes `#`:
   "However, shares rose 5%." becomes "however , # # # # .".
2. **Style transformer.** A small transformer reads these tokens and learns that paragraphs by the
   same writer should get similar vectors. It is trained further on PAN 2024's real writer changes.
3. **Word model (Plus and Pro).** DeBERTa-v3 reads two paragraphs together, real words included, and
   gives the chance that they are by two different writers.
4. **Odd one out.** Every paragraph is compared with the rest of the text, and a logistic regression
   turns the comparisons into one score per paragraph.

The hard part is **topic**: a paragraph about another subject is easy to spot, but that measures the
subject, not the writer. So Pro was trained on pairs of paragraphs about the same topic, checked so
that topic alone can't give the answer away (a topic-only model scores 51, a coin flip is 50).

## The three models

| Model | What it uses |
|---|---|
| **semcheck Lite** | the style transformer and style numbers only. The fastest |
| **semcheck Plus** | Lite + a word model fine-tuned from DeBERTa-v3-small |
| **semcheck Pro** | Lite + a word model fine-tuned from DeBERTa-v3-base on topic-matched pairs (one night on an RTX 3080) |
| **Automatic** (default) | the best one for the kind of writing, here Pro, or the next one that is installed |

semcheck Plus and Pro are fine-tuned from Microsoft's
[DeBERTa-v3](https://huggingface.co/microsoft/deberta-v3-base) (MIT licence). Their weights are too
big for GitHub, so the live app runs Lite.

## Results

All tests use writers the models never saw in training. Scores are out of 100 (50 = coin flip).

| Test | Lite | Plus | **Pro** |
|---|---|---|---|
| hidden paragraph on the **same topic**, ranked first (blogs / books / news) | 58 / 57 / 24% | 73 / 68 / 52% | **78 / 78 / 55%** |
| same topic, detection score (blogs / books / news) | 85 / 85 / 59 | 90 / 91 / 77 | **92 / 94 / 81** |
| *The Whole Family* (1908, 12 writers), planted paragraph ranked first (chance 12%) | 42% | 44% | **48%** |
| *The Whole Family*, one-writer texts with a colour by mistake | 14% | 7% | **2%** |

* **PAN 2024** (a research competition on this task, real Reddit texts): the best mix of DeBERTa-base
  and -large scores **82.6** on PAN's validation part. The winning team scored 90.3 with LLaMA-3-8B,
  about 20 times bigger.
* **Against LUAR**, a published authorship model: semcheck Pro's word model wins every test.

![same topic](plots/report_same_topic.png)

## Limitations

* **Short, polished essays.** In my own test texts the right paragraph is often ranked first, but the
  scores stay far under the colour lines, so nothing gets a colour.
* **Paraphrases.** A writer's own paragraph, reworded, keeps the same habits and is not found.
* **News** is the hardest kind of writing: edited, uniform style.
* **Short paragraphs** (under about 40 words) don't have enough to compare.

## Folders

```
SEMCHECK/
├── app.py                  Streamlit app
├── semcheck_core.py        the analysis behind the app
├── textstyle.py            shared code for the notebooks and the app
├── requirements.txt        packages for the app (CPU torch, for Streamlit Cloud)
├── requirements-train.txt  packages for the notebooks
├── data_source.txt         where the data comes from
├── DETAILS.md              every test, table and experiment
├── notebooks/              00 to 10, run them in order from inside this folder
├── models/                 semcheck/ (the main model), the DeBERTa combiners, best_model.json
├── personal_tests/         my own test texts, one planted paragraph each (+ answers.json)
├── results/                test results of every notebook (json)
└── plots/                  pictures for the README and DETAILS.md
```

| Notebook | What it does |
|---|---|
| `00_data_preparation` | downloads the news, books and blogs, splits the writers, hides the topic |
| `01_model_train_eval` | trains the style transformer and the paragraph scorer, sets the thresholds, tests |
| `02_deberta` | fine-tunes DeBERTa-small (semcheck Plus) |
| `03_deberta_no_topic` | topic-matched pairs, the leak check and the overnight run with DeBERTa-base (semcheck Pro) |
| `04_report` | draws the charts from `results/` |
| `05_personal_tests` | my own test texts |
| `06_pan_2024` | getting close to the best PAN 2024 teams |
| `07_luar_eval.py` | LUAR on the same tests |
| `08_deberta_base_combiner` | the paragraph scorer for DeBERTa-base |
| `09_best_model.py` | picks the model for "Automatic" |
| `10_whole_family.py` | the novel by 12 writers |

## How to run

```
pip install -r requirements.txt
streamlit run app.py
```

To train everything: `pip install -r requirements-train.txt`, then run the notebooks in order from
`notebooks/` on a machine with a GPU (02, 03 and 06 to 10 are optional).

## Credits

Written by Mohammed Djenadi, including the idea of a transformer that reads only grammar words and
punctuation, and of training DeBERTa on topic-matched pairs. Claude (Anthropic) added the kept-word
list used by most writers, the spaCy grammar features and the learned style spaces (SVD + LDA);
these parts are marked `# Claude added` in the code. Claude also wrote the DeBERTa notebooks (02,
03, 06, 08), the DeBERTa functions in `textstyle.py` and the model choice in the app.
