"""LUAR-MUD against semcheck's DeBERTa on the same tests. Run from notebooks/.
LUAR gives every paragraph a style vector; a writer change = low cosine similarity."""
import json
import sys
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
SMOKE = "smoke" in sys.argv

# notebook 03's setup and cleaning cells: the same paragraph table and splits
nb = json.load(open("03_deberta_no_topic.ipynb", encoding="utf-8"))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
exec(code[0])
exec(code[1])
device = DEVICE

LUAR_PATH = "../models/luar_mud"
tokenizer = AutoTokenizer.from_pretrained(LUAR_PATH)
luar = AutoModel.from_pretrained(LUAR_PATH, trust_remote_code=True).to(DEVICE).eval()


def embed(texts, max_length, batch_size=64):
    """LUAR style vector of every text (each text alone, an 'episode' of one), normalised."""
    unique = list(dict.fromkeys(texts))
    vectors = {}
    with torch.no_grad():
        for i in range(0, len(unique), batch_size):
            batch = unique[i:i + batch_size]
            t = tokenizer(batch, truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(DEVICE)
            out = luar(t["input_ids"].unsqueeze(1), t["attention_mask"].unsqueeze(1))
            out = torch.nn.functional.normalize(out, dim=1).cpu().numpy()
            vectors.update(zip(batch, out))
    return np.stack([vectors[t] for t in texts])


def change_chances(first, second, max_length):
    """1 - cosine similarity: higher = more likely two writers."""
    return 1 - (embed(first, max_length) * embed(second, max_length)).sum(axis=1)


# ---------------------------------------------------------------- PAN 2024
def read_pan(level, part):
    documents = []
    for file in sorted((DATA / "pan24" / level / part).glob("problem-*.txt")):
        lines = [line.strip() for line in file.read_text(encoding="utf-8").split("\n") if line.strip()]
        changes = json.loads(file.with_name("truth-" + file.stem + ".json").read_text())["changes"]
        if len(lines) == len(changes) + 1:
            documents.append((lines, changes))
    return documents


def pan_pairs(documents):
    first, second, labels = [], [], []
    for lines, changes in documents:
        first += lines[:-1]
        second += lines[1:]
        labels += changes
    return first, second, np.array(labels)


def best_threshold(chances, labels):
    thresholds = np.quantile(chances, np.linspace(0.02, 0.98, 97))     # LUAR's distances aren't 0..1 chances
    scores = [f1_score(labels, chances >= t, average="macro") for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


results = {"PAN 2024": {}, "same topic": {}}
started = time.time()
check, validation = {}, {}
for level in ["easy", "medium", "hard"]:
    documents = read_pan(level, "train")
    check[level] = pan_pairs(documents[int(np.ceil(0.9 * len(documents))):][:30 if SMOKE else None])
    validation[level] = pan_pairs(read_pan(level, "validation")[:30 if SMOKE else None])

# LUAR was trained on short Reddit comments: pick the token limit on the check part (never on validation)
best_length, best_check = None, -1
for max_length in [64, 128, 256, 512]:
    scores = []
    for level in ["easy", "medium", "hard"]:
        f, s, l = check[level]
        c = change_chances(f, s, max_length)
        scores.append(f1_score(l, c >= best_threshold(c, l), average="macro"))
    print(f"max_length {max_length}: check macro F1 {np.mean(scores):.3f} {np.round(scores, 3)}", flush=True)
    if np.mean(scores) > best_check:
        best_length, best_check = max_length, np.mean(scores)
print("using max_length", best_length, flush=True)

for level in ["easy", "medium", "hard"]:
    f, s, l = check[level]
    threshold = best_threshold(change_chances(f, s, best_length), l)
    f, s, l = validation[level]
    c = change_chances(f, s, best_length)
    results["PAN 2024"][level] = {"F1": round(100 * f1_score(l, c >= threshold, average="macro"), 1),
                                  "AUROC": round(100 * roc_auc_score(l, c), 1)}
    print("PAN", level, results["PAN 2024"][level], f"{(time.time() - started) / 60:.0f} min", flush=True)


# ---------------------------------------------------------------- same-topic test (notebook 03, step 7)
def make_documents_same_topic(n, seed, source):
    rng = np.random.default_rng(seed)
    table = paragraphs[(paragraphs["split"] == "test") & (paragraphs["source"] == source)]
    rows_of_text = table.groupby("text_id").groups
    long_texts = [text_id for text_id, rows in rows_of_text.items() if len(rows) >= 4]
    topic = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
    candidates = topic.fit_transform(table["text"])
    authors = table["author"].to_numpy()
    documents = []
    for d in range(n):
        rows = list(rows_of_text[long_texts[rng.integers(len(long_texts))]][:8])
        foreign = [0] * len(rows)
        if d % 2 == 1:
            position = int(rng.integers(len(rows)))
            own = [row for i, row in enumerate(rows) if i != position]
            similarity = (candidates @ topic.transform([" ".join(table.loc[own, "text"])]).T).toarray().ravel()
            similarity[authors == table.loc[own[0], "author"]] = -1
            rows[position] = table.index[similarity.argmax()]
            foreign[position] = 1
        documents.append(([table.loc[row, "text"] for row in rows], foreign))
    return documents


for kind in ["blogs", "books", "news"]:
    documents = make_documents_same_topic(50 if SMOKE else 1000, seed=2, source=kind)
    vectors = embed([t for texts, _ in documents for t in texts], best_length)
    scores, labels, top, k = [], [], [], 0
    for texts, foreign in documents:
        v = vectors[k:k + len(texts)]
        k += len(texts)
        # odd one out: how far each paragraph is from the average of the others
        change = np.array([1 - v[i] @ np.delete(v, i, axis=0).mean(axis=0) /
                           np.linalg.norm(np.delete(v, i, axis=0).mean(axis=0)) for i in range(len(texts))])
        scores += list(change)
        labels += foreign
        if 1 in foreign:
            top.append(int(np.argmax(change) == foreign.index(1)))
    results["same topic"][kind] = {"auroc": round(100 * roc_auc_score(labels, scores), 1),
                                   "top": round(100 * float(np.mean(top)), 1)}
    print("same topic", kind, results["same topic"][kind], flush=True)

results["max_length"] = best_length
if not SMOKE:
    (RESULTS / "07_luar.json").write_text(json.dumps(results, indent=1))
    print("saved", flush=True)
