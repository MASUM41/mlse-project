"""Decision table (section 7): join raw results, apply frozen thresholds, PASS/FAIL.

Sections
  tokenizer  per-tokenizer Gujarati inflation (H1 context)
  memory     predicted weights / KV pool / concurrency, which limit binds
  serving    p95 e2e at the decision concurrencies, knee, truncation validity
  quality    each metric vs that language's own BF16 baseline
  summary    one row per (size, quant): does it serve English? Gujarati? both?

Naming convention that joins serving to quality: serving --tag and quality
--size/--quant both use "<size>_<quant>", e.g. qwen2.5-7b_int4 (scripts do this).
Latency from a non-reportable machine never enters the summary (section 9).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import RAW_DIR, TABLES_DIR, best_corpus_tag, load_config  # noqa: E402
from verdicts import load_quality, load_serving  # noqa: E402

TARGET = {"en->gu": "guj_Gujr", "gu->en": "eng_Latn"}


def load_csv(name: str):
    import pandas as pd

    p = RAW_DIR / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def _row(section, model, quant, lang, metric, value, pass_fail, **kw):
    return {"section": section, "model": model, "quant": quant, "lang": lang, "metric": metric,
            "value": value, "pass_fail": pass_fail, **kw}


def build_tokenizer_section(df) -> list[dict]:
    import numpy as np

    gu = df[df.lang == "guj_Gujr"].dropna(subset=["inflation_ratio"])
    return [_row("tokenizer", tok, "-", "guj_Gujr", "inflation_ratio_median",
                 float(np.median(g.inflation_ratio)), "FAIL" if np.median(g.inflation_ratio) > 2.0 else "PASS")
            for tok, g in gu.groupby("tokenizer")]


def build_memory_section(df) -> list[dict]:
    rows = []
    for _, r in df.iterrows():
        fits = bool(r.get("fits", True))
        rows.append(_row("memory", r["model"], r["quant"], r["lang"], "max_concurrency",
                         r["max_concurrency"] if fits else 0.0, "PASS" if fits else "DOES_NOT_FIT",
                         weights_gb=r.get("weights_gb"), kv_pool_gb=r.get("kv_pool_gb"),
                         binding=r.get("binding"), machine=r.get("machine", "A")))
    return rows


def build_serving_section(df, thr: dict) -> list[dict]:
    lat = thr["latency"]
    rows = []
    df = df[~df.length_matched.astype(bool)]
    for (tag, direction, gpu), g in df.groupby(["tag", "direction", "gpu"]):
        lim = lat["p95_e2e_seconds_max"].get(gpu, float("inf"))
        reportable = bool(g.get("latency_reportable", True).all()) if "latency_reportable" in g else True
        new_fmt = "runaway_rate" in g.columns and g["runaway_rate"].notna().any()
        aggs = dict(e2e_p95=("e2e_p95", "mean"), trunc=("truncation_rate", "mean"),
                    preempt=("preemptions", "sum"), thr=("throughput_req_per_s", "mean"))
        if new_fmt:
            aggs.update(runaway=("runaway_rate", "mean"), e2e_stopped_p95=("e2e_stopped_p95", "mean"),
                        cap_limited=("ref_over_cap_rate", "max"))
        lvl = g.groupby("concurrency").agg(**aggs)
        knee = next((int(c) for c, r in lvl.iterrows() if r.e2e_p95 > lim or (r.preempt or 0) > 0), None)
        size, _, quant = tag.rpartition("_")
        lang = TARGET[direction]
        rows.append(_row("serving", size or tag, quant, lang, "knee_concurrency", knee, "n/a",
                         gpu=gpu, latency_reportable=reportable))
        for n in lat["decision_concurrency"]:
            if n not in lvl.index:
                continue
            r = lvl.loc[n]
            if new_fmt:
                # v2 rule: invalid only if the cap cannot hold the reference; loops are a finding
                pf = "INVALID_CAP" if r.cap_limited > lat["max_cap_limited_rate"] else ("PASS" if r.e2e_p95 <= lim else "FAIL")
            else:
                pf = "INVALID_TRUNCATION" if r.trunc > lat["max_truncation_rate"] else ("PASS" if r.e2e_p95 <= lim else "FAIL")
            rows.append(_row("serving", size or tag, quant, lang, f"e2e_p95_at_{n}", float(r.e2e_p95), pf,
                             gpu=gpu, latency_reportable=reportable, throughput_req_per_s=float(r.thr)))
            if new_fmt:
                rows.append(_row("serving", size or tag, quant, lang, f"runaway_rate_at_{n}", float(r.runaway), "n/a",
                                 gpu=gpu, latency_reportable=reportable))
                rows.append(_row("serving", size or tag, quant, lang, f"e2e_p95_stopped_at_{n}", float(r.e2e_stopped_p95),
                                 "n/a", gpu=gpu, latency_reportable=reportable))
    return rows


def build_quality_section(runs: list[dict], thr: dict) -> list[dict]:
    q = thr["quality"]
    floor = 0.25 + q["belebele_floor_margin"]
    by = {(r.get("size") or r["model"], r["quant"]): r for r in runs if r.get("calib") in (None, "default")}
    rows = []
    for (size, quant), r in sorted(by.items()):
        base = by.get((size, "bf16"))
        for direction, d in (r.get("chrf") or {}).items():
            if not isinstance(d, dict) or "chrf" not in d:
                continue
            lang = TARGET[direction]
            pf, extra = "BASELINE", {}
            if quant != "bf16" and base and direction in base.get("chrf", {}):
                b = base["chrf"][direction]["chrf"]
                abs_drop, rel_drop = b - d["chrf"], (b - d["chrf"]) / b if b else float("nan")
                ok = abs_drop <= q["chrf_abs_drop_max"][lang] and rel_drop <= q["chrf_rel_drop_max"][lang]
                pf = "PASS" if ok else "FAIL"
                extra = {"abs_drop": abs_drop, "rel_drop": rel_drop}
            if d["wrong_script"]["rate"] > q["max_wrong_script_rate"]:
                pf += "+WRONG_SCRIPT"
            rows.append(_row("quality", size, quant, lang, "chrf", d["chrf"], pf,
                             wrong_script_rate=d["wrong_script"]["rate"], truncation_rate=d["truncation_rate"], **extra))
        for lang, d in (r.get("bpb") or {}).items():
            pf, extra = "BASELINE", {}
            if quant != "bf16" and base and lang in base.get("bpb", {}):
                inc = d["bpb"] - base["bpb"][lang]["bpb"]
                pf, extra = ("PASS" if inc <= q["bpb_abs_increase_max"][lang] else "FAIL"), {"abs_increase": inc}
            rows.append(_row("quality", size, quant, lang, "bpb", d["bpb"], pf, source=r.get("bpb_source"), **extra))
        for lang, d in (r.get("belebele") or {}).items():
            pf, extra = "BASELINE", {}
            b_acc = (base or {}).get("belebele", {}).get(lang, {}).get("accuracy")
            if b_acc is not None and b_acc < floor:
                pf = "FLOOR"
            elif quant != "bf16" and b_acc is not None:
                drop = b_acc - d["accuracy"]
                pf, extra = ("PASS" if drop <= q["belebele_abs_drop_max"][lang] else "FAIL"), {"abs_drop": drop}
            rows.append(_row("quality", size, quant, lang, "belebele", d["accuracy"], pf, **extra))
    return rows


def build_summary(rows: list[dict], thr: dict) -> list[dict]:
    """Per (size, quant, lang): quality ok AND latency ok at every decision N."""
    import pandas as pd

    df = pd.DataFrame(rows)
    if df.empty:
        return []
    out = []
    keys = df[df.section.isin(["quality", "serving"])][["model", "quant"]].drop_duplicates()
    for _, k in keys.iterrows():
        for lang in ("eng_Latn", "guj_Gujr"):
            sub = df[(df.model == k.model) & (df.quant == k.quant) & (df.lang == lang)]
            qual = sub[sub.section == "quality"].pass_fail.astype(str)
            serv = sub[(sub.section == "serving") & sub.metric.str.startswith("e2e_p95")]
            if "latency_reportable" in serv:
                serv = serv[serv.latency_reportable.astype("boolean").fillna(True).astype(bool)]
            q_ok = None if qual.empty else not any(s.startswith("FAIL") or "WRONG_SCRIPT" in s for s in qual)
            s_ok = None if serv.empty else all(serv.pass_fail == "PASS")
            verdict = "PENDING" if q_ok is None or s_ok is None else ("SERVES" if q_ok and s_ok else "NO")
            out.append(_row("summary", k.model, k.quant, lang, "serves_language", verdict, verdict,
                            quality_ok=q_ok, latency_ok=s_ok))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import pandas as pd

    thr = load_config("thresholds")
    rows: list[dict] = []
    tok = load_csv(f"tokenizers_{args.tag or best_corpus_tag()}")
    if tok is not None:
        rows += build_tokenizer_section(tok)
    mem = load_csv("memory_model")
    if mem is not None:
        rows += build_memory_section(mem)
    serv = load_serving()
    if serv is not None and not serv.empty:
        rows += build_serving_section(serv, thr)
    rows += build_quality_section(load_quality(), thr)
    rows += build_summary(rows, thr)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "decision_table.csv", index=False)
    print(f"wrote {TABLES_DIR / 'decision_table.csv'} ({len(out)} rows)")
    if not out.empty:
        print(out.groupby(["section", "pass_fail"]).size().to_string())


if __name__ == "__main__":
    main()
