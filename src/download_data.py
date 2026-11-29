"""Native-Windows data downloader (FLORES-200 + Belebele).

Mirrors scripts/02_download_data.sh but runs on Windows Python so the CPU-side
stack stays on native Windows. Reads HF_TOKEN from the environment (never
hardcodes it). Writes aligned pairs to data/processed/flores/.

Gated repos: create a HF Read token and click "Agree to access" on each dataset
page before running.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed" / "flores"
PROC.mkdir(parents=True, exist_ok=True)
BELE = ROOT / "data" / "raw" / "belebele"
BELE.mkdir(parents=True, exist_ok=True)

TOKEN = os.environ.get("HF_TOKEN")
if not TOKEN:
    print("ERROR: HF_TOKEN not set in environment.", file=sys.stderr)
    raise SystemExit(1)


def sentence_col(ds):
    for key in ("sentence", "text", "raw"):
        if key in ds.column_names:
            return ds[key]
    raise KeyError(f"no sentence column in {ds.column_names}")


def _read_flores_parquet(lang: str, split: str):
    """Download the FLORES parquet for (lang, split) directly.

    The new `datasets` loader rejects the gated script path, but the parquet
    files load fine once access is granted. Returns the sentence column.
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "facebook/flores",
        f"data/language/{lang}/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        token=TOKEN,
    )
    df = pd.read_parquet(path)
    for col in ("sentence", "text", "raw"):
        if col in df.columns:
            return df[col].tolist()
    raise KeyError(f"no sentence column in {list(df.columns)}")


def main() -> None:
    # ---- FLORES-200 (gated: click 'Agree to access' on the dataset page) ----
    try:
        en = _read_flores_parquet("eng_Latn", "devtest")
        gu = _read_flores_parquet("guj_Gujr", "devtest")
    except Exception as e:  # noqa: BLE001
        print("FLORES devtest load failed:", type(e).__name__, e, file=sys.stderr)
        print("If gated: click 'Agree to access' at "
              "https://huggingface.co/datasets/facebook/flores and retry.", file=sys.stderr)
        raise SystemExit(1)

    (PROC / "devtest_en.txt").write_text("\n".join(en), encoding="utf-8")
    (PROC / "devtest_gu.txt").write_text("\n".join(gu), encoding="utf-8")
    print(f"wrote devtest: {len(en)} en / {len(gu)} gu")

    # ---- FLORES dev (few-shot + calibration) ----
    try:
        en_d = _read_flores_parquet("eng_Latn", "dev")
        gu_d = _read_flores_parquet("guj_Gujr", "dev")
        (PROC / "dev_en.txt").write_text("\n".join(en_d), encoding="utf-8")
        (PROC / "dev_gu.txt").write_text("\n".join(gu_d), encoding="utf-8")
        print(f"wrote dev: {len(en_d)} en / {len(gu_d)} gu")
    except Exception as e:  # noqa: BLE001
        print("dev split skipped:", type(e).__name__, e, file=sys.stderr)

    # ---- Belebele (gated) ----
    try:
        from datasets import load_dataset

        for lang in ("eng_Latn", "guj_Gujr"):
            b = load_dataset("facebook/belebele", lang, split="test", token=TOKEN)
            b.to_json(str(BELE / f"{lang}.jsonl"), force_ascii=False)
            print(f"wrote belebele {lang}: {len(b)}")
    except Exception as e:  # noqa: BLE001
        print("belebele skipped:", type(e).__name__, e, file=sys.stderr)
        print("If gated: click 'Agree to access' at "
              "https://huggingface.co/datasets/facebook/belebele", file=sys.stderr)

    # ---- OPUS-100 en-gu (UNGATED backup; always fetch) ----
    try:
        from datasets import load_dataset

        opus = load_dataset("Helsinki-NLP/opus-100", "en-gu", split="test")
        op_dir = ROOT / "data" / "processed" / "opus100"
        op_dir.mkdir(parents=True, exist_ok=True)
        pairs = [(p["translation"]["en"], p["translation"]["gu"]) for p in opus]
        pairs = [(e, g) for e, g in pairs if e.strip() and g.strip()]
        (op_dir / "devtest_en.txt").write_text("\n".join(e for e, _ in pairs), encoding="utf-8")
        (op_dir / "devtest_gu.txt").write_text("\n".join(g for _, g in pairs), encoding="utf-8")
        print(f"wrote opus100 backup: {len(pairs)} pairs -> data/processed/opus100/")
    except Exception as e:  # noqa: BLE001
        print("opus100 skipped:", type(e).__name__, e, file=sys.stderr)


if __name__ == "__main__":
    main()
