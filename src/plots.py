"""Regenerate all figures from results/raw/ (section 11: nothing hand-typed).

Usage:
    python src/plots.py --corpus opus100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import FIGURES_DIR, RAW_DIR  # noqa: E402


def plot_token_inflation(tag: str) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    path = RAW_DIR / f"tokenizers_{tag}.csv"
    if not path.exists():
        print(f"skip: {path} not found")
        return None
    df = pd.read_csv(path)
    gu = df[df["lang"] == "guj_Gujr"].dropna(subset=["inflation_ratio"])
    order = gu.groupby("tokenizer")["inflation_ratio"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(9, 5))
    data = [gu[gu.tokenizer == t]["inflation_ratio"].values for t in order]
    ax.boxplot(data, tick_labels=order, showfliers=False)
    ax.axhline(1.0, color="grey", ls="--", lw=1, label="parity (1x)")
    ax.axhline(2.0, color="red", ls="--", lw=1, label="H1 threshold (2x)")
    ax.set_ylabel("tokens_gu / tokens_en")
    ax.set_title(f"Gujarati token inflation per tokenizer ({tag})")
    ax.legend()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / f"01_token_inflation_{tag}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


def plot_memory_concurrency() -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    path = RAW_DIR / "memory_model.csv"
    if not path.exists():
        print(f"skip: {path} not found")
        return None
    df = pd.read_csv(path)
    piv = df.pivot_table(index=["model", "quant"], columns="lang", values="max_concurrency")
    fig, ax = plt.subplots(figsize=(12, 5))
    piv.plot(kind="bar", ax=ax)
    ax.set_ylabel("predicted max concurrency")
    ax.set_title("Predicted concurrency: en vs gu (24 GB budget, 0.90 util)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "02_memory_concurrency.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="opus100")
    args = ap.parse_args()
    plot_token_inflation(args.corpus)
    plot_memory_concurrency()


if __name__ == "__main__":
    main()
