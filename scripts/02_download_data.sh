#!/usr/bin/env bash
# 02 — download FLORES + Belebele data (section 2). Needs HF_TOKEN in env.
# Gated repos: after creating a Read token, click "Agree to access" on the dataset page.
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN in the environment first}"

python - <<'PY'
import os
from datasets import load_dataset
from pathlib import Path

PROC = Path("data/processed/flores"); PROC.mkdir(parents=True, exist_ok=True)
RAW = Path("data/raw/flores"); RAW.mkdir(parents=True, exist_ok=True)
BELE = Path("data/raw/belebele"); BELE.mkdir(parents=True, exist_ok=True)

tok = os.environ["HF_TOKEN"]

# FLORES-200: gated. Try the standard loader; fall back to manual if it 401s.
try:
    dt = load_dataset("facebook/flores", "eng_Latn", split="devtest", token=tok)
    dg = load_dataset("facebook/flores", "guj_Gujr", split="devtest", token=tok)
except Exception as e:
    print("standard loader failed:", e)
    print("Download FLORES+ manually from HF and place eng_Latn.devtest / guj_Gujr.devtest under data/raw/flores/")
    raise SystemExit(1)

# field name varies by version; find the sentence column
def sentences(ds):
    for key in ("sentence", "text", "raw"):
        if key in ds.column_names:
            return ds[key]
    raise KeyError(f"no sentence column in {ds.column_names}")

(PROC / "devtest_en.txt").write_text("\n".join(sentences(dt)), encoding="utf-8")
(PROC / "devtest_gu.txt").write_text("\n".join(sentences(dg)), encoding="utf-8")
print("wrote devtest_en.txt / devtest_gu.txt", len(dt), len(dg))

# dev split for few-shot + calibration
try:
    dtd = load_dataset("facebook/flores", "eng_Latn", split="dev", token=tok)
    dgd = load_dataset("facebook/flores", "guj_Gujr", split="dev", token=tok)
    (PROC / "dev_en.txt").write_text("\n".join(sentences(dtd)), encoding="utf-8")
    (PROC / "dev_gu.txt").write_text("\n".join(sentences(dgd)), encoding="utf-8")
    print("wrote dev_en.txt / dev_gu.txt")
except Exception as e:
    print("dev split skipped:", e)

# Belebele (gated) - keep both splits
try:
    for lang in ("eng_Latn", "guj_Gujr"):
        b = load_dataset("facebook/belebele", lang, split="test", token=tok)
        b.to_json(BELE / f"{lang}.jsonl")
        print("wrote", lang, len(b))
except Exception as e:
    print("belebele skipped:", e)
PY

echo "done. verify: wc -l data/processed/flores/devtest_en.txt data/processed/flores/devtest_gu.txt"
