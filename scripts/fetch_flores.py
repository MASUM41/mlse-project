import os, sys, time
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
TOK = None
try:
    TOK = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
except Exception:
    pass

from huggingface_hub import hf_hub_download

OUT = "/mnt/c/Users/masum/gujarati-24gb/data/processed/flores"
os.makedirs(OUT, exist_ok=True)

import pandas as pd

def fetch(lang, split):
    path = hf_hub_download(
        "facebook/flores",
        f"data/language/{lang}/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        token=TOK,
    )
    df = pd.read_parquet(path)
    for col in ("sentence", "text", "raw"):
        if col in df.columns:
            return df[col].tolist()
    raise KeyError(list(df.columns))

for lang, short in (("eng_Latn", "en"), ("guj_Gujr", "gu")):
    for split in ("devtest", "dev"):
        try:
            sents = fetch(lang, split)
            p = f"{OUT}/{split}_{short}.txt"
            with open(p, "w", encoding="utf-8") as f:
                f.write("\n".join(sents))
            print(f"OK {p} ({len(sents)} lines)", flush=True)
        except Exception as e:
            print(f"FAIL {lang} {split}: {type(e).__name__}: {str(e)[:120]}", flush=True)
print("FLORES DONE", flush=True)
