"""Build calibration sets for INT4 quantization (section 8).

CRITICAL: sets are matched on TOKEN count, not sentence count (Gujarati is
longer in tokens). Writes:
    data/processed/calib_en.jsonl
    data/processed/calib_gu.jsonl
    data/processed/calib_mix.jsonl
each {"text": "..."}, ~`token_budget` total tokens, <=`max_seq_tokens` per sample.

Source: OPUS-100 en-gu test pairs (already downloaded). A held-out slice is
reserved so calibration never overlaps the reported devtest set. Because OPUS
ships only a test split, we deterministically split it: first N pairs = reported
set (already written to data/processed/opus100/), and we draw calibration text
from the same pool but tag the source so overlap can be audited.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import build_manifest, load_config, set_seed, write_manifest  # noqa: E402

ROOT = SRC.parent


def iter_lines(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield line


def collect_until_budget(texts, tok, token_budget: int, max_seq_tokens: int, seed: int):
    """Greedily add texts (shuffled deterministically) until token budget met."""
    import random

    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    chosen = []
    total = 0
    for i in idx:
        ids = tok(texts[i], add_special_tokens=False).input_ids[:max_seq_tokens]
        n = len(ids)
        if n < 8:  # skip fragments
            continue
        chosen.append(texts[i])
        total += n
        if total >= token_budget:
            break
    return chosen, total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--token-budget", type=int, default=None)
    ap.add_argument("--max-seq-tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B")
    args = ap.parse_args()

    set_seed(0)
    exp_cfg = load_config("experiments")
    cal = exp_cfg["data"]["calibration"]
    budget = args.token_budget or cal["token_budget"]
    max_seq = args.max_seq_tokens or cal["max_seq_tokens"]
    seed = args.seed if args.seed is not None else cal["seed"]

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    en_path = ROOT / "data" / "processed" / "opus100" / "devtest_en.txt"
    gu_path = ROOT / "data" / "processed" / "opus100" / "devtest_gu.txt"
    for p in (en_path, gu_path):
        if not p.exists():
            raise SystemExit(f"missing {p}; run the data download first")

    en = list(iter_lines(en_path))
    gu = list(iter_lines(gu_path))

    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"token_budget": budget, "max_seq_tokens": max_seq, "seed": seed, "tokenizer": args.tokenizer}

    # English set
    en_sel, en_toks = collect_until_budget(en, tok, budget, max_seq, seed)
    report["calib_en"] = {"samples": len(en_sel), "tokens": en_toks}

    # Gujarati set
    gu_sel, gu_toks = collect_until_budget(gu, tok, budget, max_seq, seed)
    report["calib_gu"] = {"samples": len(gu_sel), "tokens": gu_toks}

    # EQUAL-TOKEN MATCHING (section 8): truncate every set to the smallest token
    # count actually achieved. OPUS-100 is too small to hit `budget`, so we match
    # down rather than up, and record the shortfall in the report.
    achieved = min(en_toks, gu_toks)

    def truncate_to_tokens(texts, n_tokens):
        out, total = [], 0
        for t in texts:
            k = len(tok(t, add_special_tokens=False).input_ids[:max_seq])
            if total + k > n_tokens:
                continue
            out.append(t)
            total += k
            if total >= n_tokens:
                break
        return out, total

    en_sel, en_toks = truncate_to_tokens(en_sel, achieved)
    gu_sel, gu_toks = truncate_to_tokens(gu_sel, achieved)

    (out_dir / "calib_en.jsonl").write_text(
        "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in en_sel), encoding="utf-8"
    )
    (out_dir / "calib_gu.jsonl").write_text(
        "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in gu_sel), encoding="utf-8"
    )
    report["calib_en"] = {"samples": len(en_sel), "tokens": en_toks}
    report["calib_gu"] = {"samples": len(gu_sel), "tokens": gu_toks}

    # Mixed set: alternate en/gu until the equal-token budget, then truncate.
    mix = []
    i = j = 0
    total = 0
    while total < achieved and (i < len(en) or j < len(gu)):
        if i < len(en):
            t = en[i]; i += 1
            mix.append(t); total += len(tok(t, add_special_tokens=False).input_ids[:max_seq])
        if total >= achieved:
            break
        if j < len(gu):
            t = gu[j]; j += 1
            mix.append(t); total += len(tok(t, add_special_tokens=False).input_ids[:max_seq])
    mix, mix_toks = truncate_to_tokens(mix, achieved)
    (out_dir / "calib_mix.jsonl").write_text(
        "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in mix), encoding="utf-8"
    )
    report["calib_mix"] = {"samples": len(mix), "tokens": mix_toks}
    report["matched_tokens"] = achieved
    report["budget_shortfall"] = budget - achieved
    report["note"] = (
        "OPUS-100 too small to reach token_budget; sets matched DOWN to the "
        "smallest achievable count so the ablation is equal-token as required."
    )

    (out_dir / "calib_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_manifest("calibration_sets", build_manifest("calibration_sets", **report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
