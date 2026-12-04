"""Build report/report.md from results/raw/ (section 13: nothing hand-typed).

Reads whatever raw outputs exist and generates a Markdown report with:
  - environment + versions
  - H1..H5 verdicts
  - tokenizer inflation table
  - memory/concurrency table
  - decision table
  - figures (references results in figures/)

Degrades gracefully: sections with missing data are marked "pending".
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import FIGURES_DIR, RAW_DIR, REPORT_DIR, TABLES_DIR, build_manifest, load_config  # noqa: E402

ROOT = SRC.parent


def _read_csv(name: str):
    import pandas as pd

    p = RAW_DIR / name
    return pd.read_csv(p) if p.exists() else None


def _load_quality_runs() -> list[dict]:
    """All results/raw/quality_*.json as dicts (for a quick capability check)."""
    import json

    out = []
    for p in sorted(RAW_DIR.glob("quality_*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            pass
    return out


def _md_table(df, floatfmt: str = "{:.3f}") -> str:
    """Minimal dataframe -> markdown table."""
    if df is None or df.empty:
        return "_pending — no data yet_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    thr = load_config("thresholds")
    man = build_manifest("report")

    parts: list[str] = []
    parts.append("# Gujarati vs English under a 24 GB GPU limit\n")
    parts.append(f"_Generated {datetime.now(timezone.utc).isoformat()} from `results/raw/`._\n")
    parts.append(f"**Thresholds version {thr['version']}** (frozen before results).\n")

    # Environment
    v = man.get("versions", {})
    parts.append("## Environment\n")
    parts.append(f"- GPU: {[g['name'] for g in man.get('gpus', [])]}")
    parts.append(f"- Python {v.get('python')}, torch {v.get('torch')}, transformers {v.get('transformers')}, vllm {v.get('vllm')}")
    parts.append(f"- git {man.get('git_hash')}\n")

    # Verdicts
    parts.append("## Hypotheses (pre-registered)\n")
    verdicts = _read_csv("hypotheses_verdict.csv") if (TABLES_DIR / "hypotheses_verdict.csv").exists() else None
    if (TABLES_DIR / "hypotheses_verdict.csv").exists():
        import pandas as pd

        verdicts = pd.read_csv(TABLES_DIR / "hypotheses_verdict.csv")
    parts.append(_md_table(verdicts[["hypothesis", "status"]] if verdicts is not None else None))
    if verdicts is not None:
        for _, r in verdicts.iterrows():
            parts.append(f"- **{r.hypothesis}** ({r.status}): `{str(r.detail)[:400]}`\n")

    # Tokenizer
    parts.append("## Experiment 1 — tokenizer inflation\n")
    summ = None
    for tag in ("flores", "belebele_flores", "opus100"):
        p = TABLES_DIR / f"tokenizers_{tag}_summary.csv"
        if p.exists():
            import pandas as pd

            summ = pd.read_csv(p)
            parts.append(f"_corpus: {tag}_\n")
            break
    parts.append(_md_table(summ))
    if summ is not None and "roundtrip_failures" in summ.columns:
        bad = summ[summ["roundtrip_failures"] > 0]
        if not bad.empty:
            names = ", ".join(f"{r.tokenizer} ({int(r.roundtrip_failures)})" for _, r in bad.iterrows())
            parts.append(
                f"\n> **Data-quality flag (sanity 10.2):** these tokenizers fail "
                f"decode(encode(x))==x on Gujarati and their ratios should be treated as "
                f"suspect: {names}.\n"
            )
    fig = next((FIGURES_DIR / f"01_token_inflation_{t}.png" for t in ("flores", "belebele_flores", "opus100")
                if (FIGURES_DIR / f"01_token_inflation_{t}.png").exists()), FIGURES_DIR / "missing.png")
    if fig.exists():
        parts.append(f"![token inflation](../figures/{fig.name})\n")

    # Memory
    parts.append("## Experiment 2 — memory model\n")
    mem = _read_csv("memory_model.csv")
    if mem is not None:
        show = mem[mem.get("machine", "A") == "A"] if "machine" in mem.columns else mem
        cols = [c for c in ("model", "quant", "lang", "weights_gb", "kv_pool_gb", "max_concurrency") if c in show.columns]
        parts.append(_md_table(show[cols]))
    else:
        parts.append("_pending_\n")

    # Decision table
    parts.append("## Decision table (section 7)\n")
    dt = _read_csv("decision_table.csv") if (TABLES_DIR / "decision_table.csv").exists() else None
    if (TABLES_DIR / "decision_table.csv").exists():
        import pandas as pd

        dt = pd.read_csv(TABLES_DIR / "decision_table.csv")
    if dt is not None and not dt.empty:
        for sec in ("summary", "quality", "serving", "memory", "tokenizer"):
            sub = dt[dt.section == sec].dropna(axis=1, how="all")
            if not sub.empty:
                parts.append(f"### {sec}\n")
                parts.append(_md_table(sub))
    else:
        parts.append("_pending_\n")

    # chrF presence: was FLORES available for this run?
    has_chrf = any("chrf" in (r.get("chrf") or {}) for r in _load_quality_runs())

    parts.append("\n## System limitations\n")
    parts.append("- **VRAM budget**: a single RTX 4090, 24 GB, run at "
                 "gpu_memory_utilization 0.90 (~22 GB usable). Models above ~11B bf16 "
                 "do not fit without quantization.\n")
    parts.append("- **Host RAM/WSL cap**: WSL sees ~31 GB; loading a ~29.5 GB bf16 model "
                 "for quantization is unsafe.\n")
    parts.append("- **Kernel gaps (sm_89)**: vLLM 0.34 FP8-KV kernels are unavailable without "
                 "a CUDA toolkit (nvcc) to JIT-compile; the default flashinfer-native path also "
                 "fails on this stack.\n")

    parts.append("\n## Future work\n")
    if not has_chrf:
        parts.append("- **chrF translation metric**: run once FLORES-200 access is granted. "
                     "The harness (quality.py --metrics chrf) is ready; BPB and Belebele already "
                     "cover quality here.\n")
    parts.append("- **Larger calibration sets**: rebuild INT4 calibration from Wikipedia "
                 "(~262k-token budget vs the ~6k tokens used), then re-quantize INT4 and rerun "
                 "the INT4 quality cells and H5.\n")
    parts.append("- **FP8 KV-cache ablation**: enable by installing a CUDA toolkit (nvcc) for "
                 "the FLASH_ATTN backend, or by upgrading vLLM to a build with precompiled FP8-KV "
                 "kernels. Script ready: scripts/retry_kvfp8.sh.\n")
    parts.append("- **14B model**: quantize using a GPU/CPU split or a second machine (bf16 "
                 "~29.5 GB exceeds the 24 GB budget and the WSL RAM cap).\n")
    parts.append("- **Second machine (RTX 5090)**: mirror the WSL stack, run the larger sizes, "
                 "and merge results; never compare latency card-to-card.\n")

    out = REPORT_DIR / "report.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out}")
    print(f"({len(''.join(parts))} chars)")


if __name__ == "__main__":
    main()
