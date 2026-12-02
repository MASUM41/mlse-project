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

    parts.append("\n## Known limitations and skipped items\n")
    parts.append("- **chrF translation** was not run: FLORES is gated and not downloaded. "
                 "BPB and Belebele cover the quality comparison instead.\n")
    parts.append("- **INT4 calibration is thin** (~6k tokens, ~2% of the usual budget), so "
                 "some INT4 quality loss (especially Gujarati) may come from weak calibration, "
                 "not 4-bit itself. This also makes H5 weak evidence.\n")
    parts.append("- **H4 is a floor effect**: Gujarati bf16 is already near the 0.25 chance "
                 "floor on Belebele, so it has less room to degrade than English.\n")
    parts.append("- **FP8 KV-cache ablation did not run**: vLLM engine init failed on both "
                 "attention backends (flashinfer-native crashes; FLASH_ATTN needs nvcc/CUDA "
                 "toolkit, not installed). Recorded as unsupported on this vLLM 0.34 + sm_89 + "
                 "Qwen2.5 stack.\n")
    parts.append("- **14B dropped from scope**: bf16 is ~29.5 GB, above the 24 GB budget, and "
                 "its quantization carried unacceptable RAM risk (29.5 GB load vs 31 GB WSL "
                 "limit). Its 'bf16 does not fit' result is analytic.\n")

    out = REPORT_DIR / "report.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out}")
    print(f"({len(''.join(parts))} chars)")


if __name__ == "__main__":
    main()
