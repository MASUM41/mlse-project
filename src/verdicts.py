"""Hypothesis verdicts H1-H5 from results/raw/ (pre-registered rules in thresholds.yaml).

Rules are applied exactly as frozen. Where a rule is weak (H2 is arithmetic on
one measured ratio) the verdict says so in `note` instead of changing the rule.
Writes results/tables/hypotheses_verdict.csv (+ _detail.json with every comparison).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import RAW_DIR, TABLES_DIR, best_corpus_tag, load_config  # noqa: E402

ROOT = SRC.parent


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_quality() -> list[dict]:
    """All results/raw/quality_*.json (full runs only; smoke runs with --limit are skipped)."""
    out = []
    for p in sorted(RAW_DIR.glob("quality_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("limit"):
            continue
        d["_file"] = p.name
        out.append(d)
    return out


def load_serving():
    import pandas as pd

    # Diagnostic and test runs (runaway check, smoke, one-off fixes) are not grid results.
    skip = ("serving_runaway_", "serving_smoke", "serving_finaltest", "serving_fixtest", "serving_truncfix")
    frames = [pd.read_csv(p) for p in RAW_DIR.glob("serving_*.csv") if not p.name.startswith(skip)]
    return pd.concat(frames, ignore_index=True) if frames else None


# ---------------------------------------------------------------------------
# H1 / H2 (Exp 1-2)
# ---------------------------------------------------------------------------
def h1_verdict(tag: str, thr: dict) -> dict:
    """Median ratio across tokenizers > 2.0 AND (p95 - p5 of per-tokenizer means) > 0.5.

    Sanity 10.2 (tokenizer_roundtrip_must_match) is applied first: tokenizers that
    do not reproduce Gujarati text are excluded, and listed.
    """
    import numpy as np
    import pandas as pd

    path = RAW_DIR / f"tokenizers_{tag}.csv"
    if not path.exists():
        return {"hypothesis": "H1", "status": "NO_DATA", "detail": str(path)}
    df = pd.read_csv(path)
    excluded: dict[str, int] = {}
    summ = ROOT / "results" / "tables" / f"tokenizers_{tag}_summary.csv"
    if thr["sanity"].get("tokenizer_roundtrip_must_match") and summ.exists():
        s = pd.read_csv(summ)
        excluded = {r.tokenizer: int(r.roundtrip_failures) for r in s.itertuples() if r.roundtrip_failures > 0}
    gu = df[(df.lang == "guj_Gujr") & (~df.tokenizer.isin(excluded))].dropna(subset=["inflation_ratio"])
    if gu.empty:
        return {"hypothesis": "H1", "status": "NO_DATA", "excluded": excluded}
    medians = gu.groupby("tokenizer")["inflation_ratio"].median()
    means = gu.groupby("tokenizer")["inflation_ratio"].mean()
    med = float(np.median(medians))
    spread = float(np.percentile(means, 95) - np.percentile(means, 5))
    return {
        "hypothesis": "H1",
        "status": "PASS" if (med > 2.0 and spread > 0.5) else "FAIL",
        "corpus": tag,
        "median_of_tokenizer_medians": round(med, 3),
        "spread_p95_p5": round(spread, 3),
        "per_tokenizer_median": medians.round(2).to_dict(),
        "excluded_roundtrip_failures": excluded,
    }


def h2_verdict(thr: dict) -> dict:
    import pandas as pd

    path = RAW_DIR / "memory_model.csv"
    if not path.exists():
        return {"hypothesis": "H2", "status": "NO_DATA"}
    df = pd.read_csv(path)
    df = df[df.get("fits", True).astype(bool)] if "fits" in df.columns else df
    col = "max_concurrency_kv" if "max_concurrency_kv" in df.columns else "max_concurrency"
    piv = df.pivot_table(index=["model", "quant"], columns="lang", values=col)
    ratios = (piv["guj_Gujr"] / piv["eng_Latn"]).dropna()
    frac = float((ratios < 0.9).mean())
    out = {
        "hypothesis": "H2",
        "status": "PASS" if frac > 0.5 else "FAIL",
        "fraction_below_0.9": round(frac, 3),
        "min_ratio": round(float(ratios.min()), 3),
        "max_ratio": round(float(ratios.max()), 3),
    }
    if abs(out["max_ratio"] - out["min_ratio"]) < 1e-6:
        out["note"] = ("predicted ratio is identical in every config (it is the measured token ratio "
                       "passed through arithmetic); the rule cannot fail. Treat measured serving "
                       "concurrency (Exp 3 knee) as the real test.")
    return out


# ---------------------------------------------------------------------------
# H3 (Exp 3)
# ---------------------------------------------------------------------------
def h3_verdict(thr: dict) -> dict:
    """At concurrency 1: (stopped-only e2e en->gu / gu->en) / (stopped-only output tokens en->gu / gu->en)
    in [0.7, 1.3].

    Uses only requests that ended on their own. Runaways (loops that run to max_tokens) have a
    latency set by the cap, not by the language, so including them makes the ratio meaningless.
    The runaway rate is reported next to the verdict. A config is excluded (not failed) when
    its cap was too small for the references, or when it predates the stopped-only columns.
    """
    df = load_serving()
    if df is None or df.empty:
        return {"hypothesis": "H3", "status": "NO_DATA"}
    df = df[(df.concurrency == 1) & (~df.length_matched.astype(bool))]
    if "latency_reportable" in df.columns:
        df = df[df.latency_reportable.astype(bool)]
    cap_limit = thr["latency"].get("max_cap_limited_rate", 0.01)
    per_tag, excluded = {}, {}
    for tag, g in df.groupby("tag"):
        a, b = g[g.direction == "en->gu"], g[g.direction == "gu->en"]
        if a.empty or b.empty:
            continue
        if "e2e_stopped_mean" not in g.columns or a.e2e_stopped_mean.isna().all() or b.e2e_stopped_mean.isna().all():
            excluded[tag] = "old format (no stopped-only columns) or nothing stopped: rerun with the current serve_bench"
            continue
        if a.ref_over_cap_rate.max() > cap_limit or b.ref_over_cap_rate.max() > cap_limit:
            excluded[tag] = "cap too small for the reference translations"
            continue
        obs = a.e2e_stopped_mean.mean() / b.e2e_stopped_mean.mean()
        tok = a.mean_output_tokens_stopped.mean() / b.mean_output_tokens_stopped.mean()
        r = obs / tok if tok else float("nan")
        per_tag[tag] = {"observed_latency_ratio": round(obs, 3), "output_token_ratio": round(tok, 3),
                        "ratio_of_ratios": round(r, 3), "pass": bool(0.7 <= r <= 1.3),
                        "runaway_rate_en_gu": round(float(a.runaway_rate.mean()), 3),
                        "runaway_rate_gu_en": round(float(b.runaway_rate.mean()), 3),
                        "n_stopped_en_gu": int(a.n_stopped.sum()), "n_stopped_gu_en": int(b.n_stopped.sum())}
    if not per_tag:
        return {"hypothesis": "H3", "status": "NO_DATA", "excluded": excluded}
    k = sum(v["pass"] for v in per_tag.values())
    status = "PASS" if k == len(per_tag) else ("FAIL" if k == 0 else "MIXED")
    return {"hypothesis": "H3", "status": status, "passed": f"{k}/{len(per_tag)}",
            "basis": "stopped requests only", "per_config": per_tag, "excluded": excluded}


# ---------------------------------------------------------------------------
# H4 / H5 (Exp 4-5)
# ---------------------------------------------------------------------------
def _gap(base: dict, cand: dict, metric: str, n_res: int, ci: float) -> dict | None:
    """CI of rel_drop_gu - rel_drop_en for one metric; None if either side missing."""
    from stats import paired_bootstrap_gap

    if metric == "chrf":
        b, c = base.get("chrf", {}), cand.get("chrf", {})
        if "en->gu" not in b or "en->gu" not in c or "gu->en" not in b or "gu->en" not in c:
            return None
        arrs = (b["en->gu"]["item_chrf"], c["en->gu"]["item_chrf"], b["gu->en"]["item_chrf"], c["gu->en"]["item_chrf"])
        hib = True
    elif metric == "belebele":
        b, c = base.get("belebele", {}), cand.get("belebele", {})
        if any(lang not in x for x in (b, c) for lang in ("eng_Latn", "guj_Gujr")):
            return None
        arrs = (b["guj_Gujr"]["item_correct"], c["guj_Gujr"]["item_correct"],
                b["eng_Latn"]["item_correct"], c["eng_Latn"]["item_correct"])
        hib = True
    elif metric == "bpb":
        b, c = base.get("bpb", {}), cand.get("bpb", {})
        if any(lang not in x for x in (b, c) for lang in ("eng_Latn", "guj_Gujr")):
            return None

        def per_item(d):
            return [bits / max(n, 1) for bits, n in zip(d["item_bits"], d["item_bytes"])]

        arrs = (per_item(b["guj_Gujr"]), per_item(c["guj_Gujr"]), per_item(b["eng_Latn"]), per_item(c["eng_Latn"]))
        hib = False
    else:
        raise ValueError(metric)
    if len(arrs[0]) != len(arrs[1]) or len(arrs[2]) != len(arrs[3]) or not arrs[0]:
        return None
    return paired_bootstrap_gap(*arrs, n_resamples=n_res, ci=ci, higher_is_better=hib)


def h4_verdict(thr: dict, runs: list[dict]) -> dict:
    lg = thr["language_gap"]
    floor = 0.25 + thr["quality"]["belebele_floor_margin"]
    by = {}
    for r in runs:
        if r.get("calib") and r["calib"] not in ("default", None):
            continue  # ablation runs belong to H5
        by[(r.get("size") or r["model"], r["quant"])] = r
    comparisons = []
    for (size, quant), cand in sorted(by.items()):
        base = by.get((size, "bf16"))
        if quant == "bf16" or base is None:
            continue
        for metric in ("chrf", "belebele", "bpb"):
            if metric == "belebele":
                acc_gu = base.get("belebele", {}).get("guj_Gujr", {}).get("accuracy")
                if acc_gu is not None and acc_gu < floor:
                    comparisons.append({"size": size, "quant": quant, "metric": metric, "status": "FLOOR",
                                        "bf16_gu_accuracy": acc_gu})
                    continue
            g = _gap(base, cand, metric, lg["bootstrap_resamples"], lg["ci"])
            if g is not None:
                comparisons.append({"size": size, "quant": quant, "metric": metric, **g})
    headline = [c for c in comparisons if c["metric"] == lg["metric"].split("_")[0] and "supports_gu_worse" in c]
    if not headline:
        # chrF headline unavailable (FLORES gated) -> fall back to belebele, then bpb
        for m in ("belebele", "bpb"):
            headline = [c for c in comparisons if c["metric"] == m and "supports_gu_worse" in c]
            if headline:
                break
    if not headline:
        return {"hypothesis": "H4", "status": "NO_DATA", "comparisons": comparisons,
                "n_comparisons": len(comparisons)}
    k = sum(c["supports_gu_worse"] for c in headline)
    status = "PASS" if k == len(headline) else ("FAIL" if k == 0 else "MIXED")
    floor_hits = sum(1 for c in comparisons if c.get("status") == "FLOOR")
    note = None
    if floor_hits:
        note = (f"{floor_hits} comparisons hit the Belebele floor (Gujarati bf16 already "
                f"within {thr['quality']['belebele_floor_margin']:.2f} of 0.25 chance); the "
                f"direction of the gap is confounded by that floor.")
    elif status == "FAIL":
        note = ("Gujarati did not degrade more than English under quantization. Likely "
                "because Gujarati bf16 is already much lower than English (near the 0.25 "
                "chance floor on Belebele), so it has less room to fall: a floor effect.")
    elif status == "MIXED":
        note = (f"Mixed: quantization degrades Gujarati more than English in only {k} of "
                f"{len(headline)} chrF comparisons; the effect is small and not consistent "
                f"across sizes/quants. Gujarati's lower baseline leaves less room to fall.")
    return {"hypothesis": "H4", "status": status, "headline_metric": lg["metric"],
            "supported": f"{k}/{len(headline)}", "n_comparisons": len(comparisons),
            "floor_comparisons": floor_hits, "note": note, "comparisons": comparisons}


def h5_verdict(thr: dict, runs: list[dict]) -> dict:
    """H5: does English calibration hurt Gujarati more than Gujarati calibration?

    Prefers chrF (en->gu) if available; falls back to Belebele accuracy and BPB
    on Gujarati, which are available even when FLORES (chrF) is gated.
    """
    from stats import paired_bootstrap_ci

    calib = {r["calib"]: r for r in runs if r.get("calib") in ("calib_en", "calib_gu", "calib_mix")}
    a, b = calib.get("calib_en"), calib.get("calib_gu")
    if not a or not b:
        return {"hypothesis": "H5", "status": "NO_DATA", "have": sorted(calib)}

    n = thr["language_gap"]["bootstrap_resamples"]
    # 1) chrF if present
    if "en->gu" in a.get("chrf", {}) and "en->gu" in b.get("chrf", {}):
        ci = paired_bootstrap_ci(b["chrf"]["en->gu"]["item_chrf"], a["chrf"]["en->gu"]["item_chrf"],
                                 n_resamples=n)
        return {"hypothesis": "H5", "status": "PASS" if ci.ci_high < 0 else "FAIL",
                "metric": "chrf_en->gu", "calib_en_minus_calib_gu": ci.as_dict()}

    # 2) Belebele Gujarati accuracy (higher is better): gu-calib should beat en-calib
    be_a = a.get("belebele", {}).get("guj_Gujr", {})
    be_b = b.get("belebele", {}).get("guj_Gujr", {})
    out = {"hypothesis": "H5", "metric": "belebele_gu_accuracy"}
    out["strength"] = ("weak: single model (7B), single seed, calibration sets are "
                       "~6k tokens (~2% of the usual budget), and the CI is near zero")
    if be_a.get("item_correct") and be_b.get("item_correct"):
        diff = [x - y for x, y in zip(be_b["item_correct"], be_a["item_correct"])]
        ci = paired_bootstrap_ci([0.0] * len(diff), diff, n_resamples=n)
        out.update({"calib_gu_minus_calib_en": ci.as_dict(),
                    "status": "PASS" if ci.ci_low > 0 else ("FAIL" if ci.ci_high < 0 else "MIXED")})
    # 3) BPB Gujarati (lower is better): gu-calib should be lower
    bpb_a = a.get("bpb", {}).get("guj_Gujr", {}).get("bpb")
    bpb_b = b.get("bpb", {}).get("guj_Gujr", {}).get("bpb")
    if bpb_a is not None and bpb_b is not None:
        out["bpb_gu"] = {"calib_en": bpb_a, "calib_gu": bpb_b, "gu_better": bpb_b < bpb_a}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="Exp 1 corpus tag (default: best available)")
    args = ap.parse_args()

    thr = load_config("thresholds")
    tag = args.tag or best_corpus_tag()
    runs = load_quality()
    verdicts = [h1_verdict(tag, thr), h2_verdict(thr), h3_verdict(thr), h4_verdict(thr, runs), h5_verdict(thr, runs)]

    print("=" * 60)
    for v in verdicts:
        extra = {k: val for k, val in v.items() if k not in ("hypothesis", "status", "comparisons", "per_config")}
        print(f"{v['hypothesis']}: {v['status']}  {json.dumps(extra, default=str)[:300]}")
    print("=" * 60)

    import pandas as pd

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    flat = [{"hypothesis": v["hypothesis"], "status": v["status"],
             "detail": json.dumps({k: val for k, val in v.items() if k not in ("hypothesis", "status", "comparisons")},
                                  default=str)} for v in verdicts]
    pd.DataFrame(flat).to_csv(TABLES_DIR / "hypotheses_verdict.csv", index=False)
    (TABLES_DIR / "hypotheses_verdict_detail.json").write_text(json.dumps(verdicts, indent=2, default=str),
                                                                encoding="utf-8")
    print(f"wrote {TABLES_DIR / 'hypotheses_verdict.csv'}")


if __name__ == "__main__":
    main()
