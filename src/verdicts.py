"""Hypothesis verdicts from results/raw/ (section 0 falsifiable rules).

Reads thresholds.yaml hypotheses rules and the raw summary files, prints
PASS/FAIL and writes results/tables/hypotheses_verdict.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import TABLES_DIR, load_config, load_yaml  # noqa: E402

ROOT = SRC.parent


def h1_verdict(tag: str, thr: dict) -> dict:
    """H1: median ratio across tokenizers > 2.0 AND (p95 - p5 of means) > 0.5."""
    import numpy as np
    import pandas as pd

    path = ROOT / "results" / "raw" / f"tokenizers_{tag}.csv"
    if not path.exists():
        return {"hypothesis": "H1", "status": "NO_DATA", "detail": str(path)}
    df = pd.read_csv(path)
    gu = df[df.lang == "guj_Gujr"].dropna(subset=["inflation_ratio"])
    medians = gu.groupby("tokenizer")["inflation_ratio"].median()
    means = gu.groupby("tokenizer")["inflation_ratio"].mean()
    med_of_medians = float(np.median(medians))
    spread = float(np.percentile(means, 95) - np.percentile(means, 5))
    passed = (med_of_medians > 2.0) and (spread > 0.5)
    return {
        "hypothesis": "H1",
        "status": "PASS" if passed else "FAIL",
        "median_of_tokenizer_medians": med_of_medians,
        "spread_p95_p5": spread,
        "per_tokenizer_median": medians.round(2).to_dict(),
    }


def h2_verdict(thr: dict) -> dict:
    """H2: gu/en concurrency ratio < 0.9 for >50% of configs."""
    import pandas as pd

    path = ROOT / "results" / "raw" / "memory_model.csv"
    if not path.exists():
        return {"hypothesis": "H2", "status": "NO_DATA", "detail": str(path)}
    df = pd.read_csv(path)
    piv = df.pivot_table(index=["model", "quant"], columns="lang", values="max_concurrency")
    ratios = (piv["guj_Gujr"] / piv["eng_Latn"]).dropna()
    frac_below = float((ratios < 0.9).mean())
    passed = frac_below > 0.5
    return {
        "hypothesis": "H2",
        "status": "PASS" if passed else "FAIL",
        "fraction_below_0.9": round(frac_below, 3),
        "min_ratio": round(float(ratios.min()), 3),
        "max_ratio": round(float(ratios.max()), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="opus100")
    args = ap.parse_args()

    thr = load_config("thresholds")
    verdicts = [h1_verdict(args.tag, thr), h2_verdict(thr)]

    print("=" * 60)
    for v in verdicts:
        print(f"{v['hypothesis']}: {v['status']}")
        for k, val in v.items():
            if k not in ("hypothesis", "status"):
                print(f"    {k}: {val}")
    print("=" * 60)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    flat = [{"hypothesis": v["hypothesis"], "status": v["status"], "detail": json.dumps({k: val for k, val in v.items() if k not in ('hypothesis', 'status')})} for v in verdicts]
    pd.DataFrame(flat).to_csv(TABLES_DIR / "hypotheses_verdict.csv", index=False)
    print(f"wrote {TABLES_DIR / 'hypotheses_verdict.csv'}")


if __name__ == "__main__":
    main()
