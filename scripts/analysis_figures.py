"""Generate the three analysis figures the rubric/demo asks for.

1. Latency vs concurrency (TTFT + e2e p95, en vs gu) per model size - the H2/H3 trade-off.
2. Throughput vs concurrency, en vs gu.
3. Quality vs quant level (chrF, Belebele, BPB), en vs gu, one line per size.
Reads results/raw only; writes figures/.
"""
from __future__ import annotations

import json, glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path("/mnt/c/Users/masum/gujarati-24gb")
RAW = ROOT / "results" / "raw"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SIZES = ["qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"]
QUANTS = ["bf16", "fp8", "int8", "int4"]
CMAP = {"en": "#1f77b4", "gu": "#d62728"}

def serve_frame(tag):
    files = sorted(glob.glob(str(RAW / f"serving_{tag}_*_en_gu*.csv"))) + \
            sorted(glob.glob(str(RAW / f"serving_{tag}_*_gu_en*.csv")))
    rows = []
    for f in files:
        d = pd.read_csv(f)
        d["file"] = Path(f).name
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else None

# ---- Figure 1+2: latency and throughput vs concurrency ----
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for col, size in enumerate(SIZES):
    for lang, direction in (("en", "gu_en"), ("gu", "en_gu")):
        for high, label_suffix in ((False, ""), (True, " (high)")):
            f = RAW / f"serving_{size}_bf16_{direction}{'_high' if high else ''}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            g = d.groupby("concurrency").agg(
                e2e_p95=("e2e_p95", "mean"),
                ttft_p95=("ttft_p95", "mean"),
                thr=("throughput_req_per_s", "mean"),
            ).reset_index()
            axes[0, col].plot(g.concurrency, g.e2e_p95, "o-",
                              color=CMAP[lang], alpha=0.6 if high else 1.0,
                              label=f"{lang}{label_suffix}")
            axes[1, col].plot(g.concurrency, g.thr, "o-",
                              color=CMAP[lang], alpha=0.6 if high else 1.0,
                              label=f"{lang}{label_suffix}")
    axes[0, col].set(xscale="log", yscale="log", title=f"{size} bf16",
                     xlabel="concurrency", ylabel="e2e p95 (s)")
    axes[1, col].set(xscale="log", title=f"{size} bf16",
                     xlabel="concurrency", ylabel="requests/s")
    for r in (0, 1):
        axes[r, col].grid(alpha=0.3)
        axes[r, col].legend(fontsize=8)
fig.suptitle("Serving: per-sentence latency and throughput vs concurrency (en vs gu)")
fig.tight_layout()
fig.savefig(FIG / "03_latency_concurrency.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Figure 3: quality vs quant ----
def qval(size, quant, metric, lang):
    d = json.loads((RAW / f"quality_{size}_{quant}.json").read_text(encoding="utf-8"))
    if metric == "chrf":
        return d["chrf"]["en->gu" if lang == "gu" else "gu->en"]["chrf"]
    if metric == "belebele":
        return d["belebele"][f"{'eng_Latn' if lang=='en' else 'guj_Gujr'}"]["accuracy"]
    if metric == "bpb":
        return d["bpb"][f"{'eng_Latn' if lang=='en' else 'guj_Gujr'}"]["bpb"]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, metric, ylab in ((axes[0], "chrf", "chrF++ (higher)"),
                          (axes[1], "belebele", "Belebele acc (higher)"),
                          (axes[2], "bpb", "BPB (lower)")):
    for size in SIZES:
        for lang, mk in (("en", "o-"), ("gu", "s--")):
            ys = [qval(size, q, metric, lang) for q in QUANTS]
            ax.plot(QUANTS, ys, mk, label=f"{size} {lang}")
    ax.set(xlabel="quant", ylabel=ylab)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
fig.suptitle("Quality vs quantization level (en vs gu)")
fig.tight_layout()
fig.savefig(FIG / "04_quality_vs_quant.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("wrote figures/03_latency_concurrency.png, figures/04_quality_vs_quant.png")
