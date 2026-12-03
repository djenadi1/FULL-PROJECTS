"""The Whole Family (1908): one novel written by 12 writers, one chapter each (Project Gutenberg eBook #5066).
A real test: I take 7 paragraphs of one writer's chapter, put one paragraph from another writer's chapter
somewhere in between, and see if semcheck finds it. Every third text has no planted paragraph (one writer only).

Put the book in data/whole_family/whole_family.txt (https://gutenberg.pglaf.org, eBook #5066).
Run from notebooks/ after notebooks 02, 03 and 08. Results: results/10_whole_family.json
Henry James was one of the training writers in notebook 00, so the numbers are also given without him."""
import json
import re
import sys

import numpy as np

sys.path.insert(0, "..")
import semcheck_core as core  # noqa: E402

raw = open("../data/whole_family/whole_family.txt", encoding="utf-8", errors="replace").read().replace("\r\n", "\n")
if "End of the Project Gutenberg" in raw:
    raw = raw[:raw.find("End of the Project Gutenberg")]
# chapter titles look like "I. THE FATHER, by William Dean Howells"
heads = list(re.finditer(r"^([IVX]+)\. THE [A-Z\-' ]+, [Bb]y (.+)$|^(XI)\. PEGGY, by (.+)$", raw, flags=re.M))
chapters = []
for i, head in enumerate(heads):
    author = (head.group(2) or head.group(4)).strip()
    body = raw[head.end(): heads[i + 1].start() if i + 1 < len(heads) else len(raw)]
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body)]
    paragraphs = [p for p in paragraphs if len(p.split()) >= 50]      # real paragraphs, long enough to judge
    chapters.append((author, paragraphs))
    print(f"{author:32s} {len(paragraphs)} long paragraphs")

rng = np.random.default_rng(0)
models = ["lite", "plus", "pro"]
rows = []
for c, (author, paragraphs) in enumerate(chapters):
    for trial in range(12):
        start = int(rng.integers(0, len(paragraphs) - 7))
        block = paragraphs[start:start + 7]
        if trial % 3 == 2:                                    # every third text: one writer only
            planted, other = None, None
        else:
            other = int(rng.choice([k for k in range(len(chapters)) if k != c]))
            position = int(rng.integers(0, 8))
            stranger = chapters[other][1][int(rng.integers(len(chapters[other][1])))]
            block = block[:position] + [stranger] + block[position:]
            planted = position + 1
        text = "\n\n".join(block)
        row = {"host": author, "other": chapters[other][0] if other is not None else None, "planted": planted}
        for m in models:
            result = core.analyze(text, "books", "medium", m)
            checked = [p for p in result["paragraphs"] if p["checked"]]
            row[m] = {"top": result["check_first"], "label": result["label"], "top_score": round(result["top_score"], 3),
                      "planted_label": checked[planted - 1]["label"] if planted else None,
                      "planted_rank": checked[planted - 1]["rank"] if planted else None, "n": len(checked)}
        rows.append(row)
    print(author, "done", flush=True)
json.dump(rows, open("../results/10_whole_family.json", "w", encoding="utf-8"), indent=1)

for name, keep in [("all writers", lambda r: True),
                   ("without Henry James", lambda r: "James" not in r["host"] and "James" not in (r["other"] or ""))]:
    hidden = [r for r in rows if keep(r) and r["planted"]]
    clean = [r for r in rows if keep(r) and not r["planted"]]
    print(f"\n{name}: {len(hidden)} texts with a planted paragraph, {len(clean)} one-writer texts")
    for m in models:
        first = np.mean([r[m]["planted_rank"] == 1 for r in hidden])
        top2 = np.mean([r[m]["planted_rank"] <= 2 for r in hidden])
        chance = np.mean([1 / r[m]["n"] for r in hidden])
        coloured = np.mean([r[m]["planted_label"] != "original" for r in hidden])
        false = np.mean([r[m]["label"] != "original" for r in clean])
        print(f"  {core.NAMES[m]:14s} ranked 1st {first:4.0%} (chance {chance:.0%}), top 2 {top2:4.0%}, "
              f"coloured {coloured:4.0%}, one-writer texts with a colour {false:4.0%}")
