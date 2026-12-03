"""Writes models/best_model.json for the "Automatic" model choice (the app): per kind of writing,
the semcheck models ranked by how well they found the hidden paragraph in the same-topic test (AUROC),
best first. Same test texts for all three (seed 2). Run from notebooks/ after notebooks 02 and 08.

semcheck Lite = the style transformer and style numbers only (notebook 01)
semcheck Plus = Lite + a word model fine-tuned from DeBERTa-v3-small (notebook 02)
semcheck Pro  = Lite + a word model fine-tuned from DeBERTa-v3-base on topic-matched pairs (notebooks 03 and 08)"""
import json
from pathlib import Path

RESULTS = Path("../results")
plus = json.loads((RESULTS / "02_deberta.json").read_text())["same topic"]
pro = json.loads((RESULTS / "08_deberta_base_combiner.json").read_text())["same topic"]

ranking = {}
for kind in ["blogs", "books", "news"]:
    scores = {"lite": plus[kind]["old auroc"],      # notebook 01's paragraph scorer
              "plus": plus[kind]["auroc"],          # notebook 02's combiner
              "pro": pro[kind]["auroc"]}            # notebook 08's combiner
    ranking[kind] = sorted(scores, key=scores.get, reverse=True)
    print(kind, {model: scores[model] for model in ranking[kind]})
Path("../models/best_model.json").write_text(json.dumps(ranking, indent=1))
print("saved ../models/best_model.json")
