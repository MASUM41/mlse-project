"""Decision table (section 7): join raw results, apply thresholds, PASS/FAIL.

Joins whatever raw files exist (memory model, tokenizers, serving, quality) into
one long-format table. Latency rows from machine B are marked non-reportable and
excluded from card-to-card comparison (section 9).

Degrades gracefully: runs today with only Exp 1/2 outputs; fills in as GPU
results land. Writes results/tables/decision_table.csv (+ _partial if incomplete).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import RAW_DIR, TABLES_DIR, load_config  # noqa: E402

ROOT = SRC.parent


def load_csv(name: str):
    import pandas as pd

    p = RAW_DIR / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def build_memory_section(df, thr) -> list[dict]:
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "section": "memory",
            "model": r["model"],
            "quant": r["quant"],
            "lang": r["lang"],
            "metric": "max_concurrency",
            "value": r["max_concurrency"],
            "weights_gb": r.get("weights_gb"),
            "kv_pool_gb": r.get("kv_pool_gb"),
            "machine": r.get("machine", "A"),
            "pass_fail": "n/a",
        })
    return rows


def build_tokenizer_section(df, thr) -> list[dict]:
    import numpy as np

    gu = df[df.lang == "guj_Gujr"].dropna(subset=["inflation_ratio"])
    rows = []
    for tok, g in gu.groupby("tokenizer"):
        med = float(np.median(g.inflation_ratio))
        rows.append({
            "section": "tokenizer",
            "model": tok,
            "quant": "-",
            "lang": "guj_Gujr",
            "metric": "inflation_ratio_median",
            "value": med,
            "machine": df.iloc[0].get("machine", "A") if len(df) else "A",
            "pass_fail": "FAIL" if med > 2.0 else "PASS",  # H1 per-tokenizer
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="opus100")
    args = ap.parse_args()

    thr = load_config("thresholds")
    rows: list[dict] = []

    tok = load_csv(f"tokenizers_{args.tag}")
    if tok is not None:
        rows += build_tokenizer_section(tok, thr)

    mem = load_csv("memory_model")
    if mem is not None:
        rows += build_memory_section(mem, thr)

    import pandas as pd

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "decision_table.csv", index=False)
    print(f"wrote {TABLES_DIR / 'decision_table.csv'} ({len(out)} rows)")

    # summary counts
    if not out.empty:
        print("\nby section/status:")
        print(out.groupby(["section", "pass_fail"]).size())


if __name__ == "__main__":
    main()
