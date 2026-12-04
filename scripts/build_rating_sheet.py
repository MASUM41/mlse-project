"""Build a human-rating sheet for chrF-vs-human correlation (rubric item).

Samples 40 FLORES devtest sentences, extracts en->gu translations from
7B bf16, 7B int4, and 1.5B bf16, anonymizes them as A/B/C, and writes:
  - results/tables/rating_sheet.csv       (English + A/B/C, empty 1-5 columns)
  - results/tables/rating_sheet.md        (printable sheet)
  - results/tables/rating_chrf_scores.csv (chrF scores per item for Spearman)
"""
from __future__ import annotations

import json, random, csv
from pathlib import Path

ROOT = Path("/mnt/c/Users/masum/gujarati-24gb")
RAW = ROOT / "results" / "raw"
TBL = ROOT / "results" / "tables"
TBL.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("qwen2.5-7b_bf16", "A"),
    ("qwen2.5-7b_int4", "B"),
    ("qwen2.5-1.5b_bf16", "C"),
]
N = 40
SEED = 7

en_lines = (ROOT / "data/processed/flores/devtest_en.txt").read_text(encoding="utf-8").splitlines()
random.Random(SEED)
idx = random.Random(SEED).sample(range(len(en_lines)), N)

cells = {}
for name, _ in MODELS:
    d = json.loads((RAW / f"quality_{name}.json").read_text(encoding="utf-8"))
    c = d["chrf"]["en->gu"]
    cells[name] = {"hyps": c["hyps"], "item_chrf": c["item_chrf"]}

rows, chrf_rows = [], []
for k, i in enumerate(idx):
    src = en_lines[i]
    row = {"id": k + 1, "flores_idx": i, "english": src}
    srow = {"id": k + 1, "flores_idx": i}
    for name, letter in MODELS:
        row[f"translation_{letter}"] = cells[name]["hyps"][i]
        srow[f"chrf_{letter}_{name}"] = round(cells[name]["item_chrf"][i], 2)
    rows.append(row)
    chrf_rows.append(srow)

with open(TBL / "rating_sheet.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["rate_A", "rate_B", "rate_C"])
    w.writeheader()
    for r in rows:
        w.writerow({**r, "rate_A": "", "rate_B": "", "rate_C": ""})

with open(TBL / "rating_chrf_scores.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(chrf_rows[0].keys()))
    w.writeheader()
    w.writerows(chrf_rows)

with open(TBL / "rating_sheet.md", "w", encoding="utf-8") as f:
    f.write("# Gujarati translation rating sheet (1-5)\n\n")
    f.write("Rate each translation A/B/C from 1 (wrong/garbage) to 5 (perfect). "
            "Judge meaning accuracy first, then fluency.\n\n")
    for r in rows:
        f.write(f"## {r['id']}. {r['english']}\n\n")
        f.write(f"**A:** {r['translation_A']}\n\n")
        f.write(f"**B:** {r['translation_B']}\n\n")
        f.write(f"**C:** {r['translation_C']}\n\n")
        f.write("Rate: A __  B __  C __\n\n---\n\n")

print(f"wrote {TBL}/rating_sheet.csv, rating_sheet.md, rating_chrf_scores.csv ({N} items x 3 models)")
