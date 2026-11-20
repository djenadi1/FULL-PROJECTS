# semcheck: an authorship consistency checker for typed text

Was this text written by one person, or is one paragraph by someone else? semcheck compares every
paragraph of a typed text with the rest of the same text and ranks them from least to most
consistent. It looks only at *how* a paragraph is written (grammar words, punctuation, sentence
building), never at *what* it is about, and gives a FLAG when one paragraph clearly doesn't match
the writer's style.

A FLAG means "look at this paragraph more closely". It is not proof of anything: people write
differently on a bad day, under time pressure or after an editor.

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

## Files

| File | What it does |
|---|---|
| `00_data_preparation.ipynb` | downloads the news, books and blogs, splits the writers, hides the topic, builds the phrasing and grammar style spaces |
| `01_model_train_eval.ipynb` | topic-free paragraphs, trains the style transformer, trains it on PAN 2024, trains the paragraph scorer, sets the thresholds, tests |
| `textstyle.py` | masking, grammar tags, style numbers, the odd-one-out comparison and the style transformer, used by the notebooks and the app |
| `app.py` | Streamlit app: paste a text, choose the kind of writing, get a check-first ranking and FLAG / NO FLAG |
| `models/` | the style spaces, kept words, style transformer, vocabulary and paragraph scorer used by the app |

Run the notebooks in order on a machine with a GPU (`pip install -r requirements.txt`), then start
the app with `streamlit run app.py`.

## Credits

Written by Mohammed Djenadi, including the idea of a transformer that reads only grammar words and
punctuation. Claude (Anthropic) added the kept-word list used by most writers, the spaCy grammar
features and the learned style spaces (SVD + LDA); these parts are marked `# Claude added` in the
code.
