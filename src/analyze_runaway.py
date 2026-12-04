"""Why do serving requests hit max_tokens? (Step 1 diagnosis)

Reads the per-request outputs written by serve_bench.py
(results/raw/serving_*_requests.jsonl), looks up each request's reference
translation (same line of the other language's file), and puts every request
into one class:

  stopped        ended on its own (end-of-turn or newline)
  loop           hit the cap while repeating itself (>= 30% duplicate word 4-grams)
  cap_too_small  hit the cap, no loop, and the reference translation itself is
                 longer than ~90% of the cap -> the cap, not the model, is the problem
  wrong_language hit the cap, no loop, output mostly not in the target script
  overlong       hit the cap, no loop, reference fits, right script -> the model
                 kept writing past a complete translation (extra content)

Writes
  results/tables/runaway_summary.csv    one row per (run, direction, cap)
  results/tables/runaway_requests.csv   one row per request (no text)
  results/tables/runaway_examples.md    sample outputs per class, to read by eye

Usage
  python src/analyze_runaway.py                         # every *_requests.jsonl
  python src/analyze_runaway.py --files results/raw/serving_runaway7b_cap768_en_gu_requests.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

ROOT = SRC.parent
TABLES = ROOT / "results" / "tables"
LOOP_DUP = 0.30        # duplicate 4-gram share that counts as a loop
CAP_FRACTION = 0.90    # reference >= 90% of cap -> cap is the limit
SCRIPT_MIN = 0.80      # below this share of target-script letters -> wrong language
CLASSES = ("stopped", "loop", "cap_too_small", "wrong_language", "overlong")


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------
def dup_ngram_share(text: str, n: int = 4) -> float:
    """Share of word n-grams that repeat an earlier one. ~0 for normal prose."""
    w = text.split()
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def script_share(text: str, target_lang: str) -> float:
    """Share of letters in the target script (Gujarati block, or Latin a-z)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    if target_lang == "gu":
        hit = sum(1 for c in letters if 0x0A80 <= ord(c) <= 0x0AFF)
    else:
        hit = sum(1 for c in letters if "a" <= c.lower() <= "z")
    return hit / len(letters)


def classify(finish_reason: str | None, dup: float, ref_tokens: int, cap: int, script: float) -> str:
    if finish_reason != "length":
        return "stopped"
    if dup >= LOOP_DUP:
        return "loop"
    if ref_tokens >= CAP_FRACTION * cap:
        return "cap_too_small"
    if script < SCRIPT_MIN:
        return "wrong_language"
    return "overlong"


# ---------------------------------------------------------------------------
def load_refs(source: str, lang: str) -> list[str]:
    p = ROOT / "data" / "processed" / source / f"devtest_{lang}.txt"
    return [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--examples", type=int, default=5, help="examples per class in the .md")
    args = ap.parse_args()

    files = args.files or sorted(glob.glob(str(ROOT / "results" / "raw" / "serving_*_requests.jsonl")))
    if not files:
        raise SystemExit("no *_requests.jsonl found; run serve_bench.py (natural mode) first")

    from transformers import AutoTokenizer
    import pandas as pd

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    ref_cache: dict[tuple[str, str], list[str]] = {}
    ref_tok_cache: dict[tuple[str, str, int], int] = {}

    rows, texts = [], []
    for f in files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error"):
                continue
            tgt = "gu" if r["direction"] == "en->gu" else "en"
            key = (r["source"], tgt)
            if key not in ref_cache:
                ref_cache[key] = load_refs(*key)
            ref = ref_cache[key][r["src_idx"]]
            k2 = (r["source"], tgt, r["src_idx"])
            if k2 not in ref_tok_cache:
                ref_tok_cache[k2] = len(tok(ref, add_special_tokens=False).input_ids)
            ref_tokens = ref_tok_cache[k2]
            text = r.get("text") or ""
            dup = dup_ngram_share(text)
            scr = script_share(text, tgt)
            cls = classify(r.get("finish_reason"), dup, ref_tokens, r["max_tokens"], scr)
            rows.append({
                "file": Path(f).name, "tag": r["tag"], "direction": r["direction"], "max_tokens": r["max_tokens"],
                "concurrency": r["concurrency"], "src_idx": r["src_idx"], "finish_reason": r.get("finish_reason"),
                "class": cls, "out_tokens": r.get("n_output_tokens"), "ref_tokens": ref_tokens,
                "out_over_ref": (r.get("n_output_tokens") or 0) / max(ref_tokens, 1),
                "dup4": round(dup, 3), "script_share": round(scr, 3), "e2e": r.get("e2e"),
            })
            texts.append((cls, r, ref, ref_tokens, dup))

    df = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / "runaway_requests.csv", index=False)

    summ = []
    for (tag, direction, cap), g in df.groupby(["tag", "direction", "max_tokens"]):
        c = Counter(g["class"])
        n = len(g)
        stopped = g[g["class"] == "stopped"]
        summ.append({
            "tag": tag, "direction": direction, "max_tokens": cap, "n": n,
            **{f"{k}_pct": round(100 * c.get(k, 0) / n, 1) for k in CLASSES},
            "refs_over_cap_pct": round(100 * (g.ref_tokens >= cap).mean(), 1),
            "stopped_out_over_ref_median": round(stopped.out_over_ref.median(), 2) if len(stopped) else None,
            "mean_out_tokens": round(g.out_tokens.mean(), 1),
            "mean_ref_tokens": round(g.ref_tokens.mean(), 1),
            "mean_e2e_s": round(g.e2e.mean(), 3),
            "mean_e2e_stopped_s": round(stopped.e2e.mean(), 3) if len(stopped) else None,
        })
    sdf = pd.DataFrame(summ)
    sdf.to_csv(TABLES / "runaway_summary.csv", index=False)
    print(sdf.to_string(index=False))

    # examples to read by eye
    md = ["# Runaway examples\n", "Generated by src/analyze_runaway.py. "
          "Head and tail of each output; the reference is the expected translation.\n"]
    for cls in CLASSES[1:] + ("stopped",):
        ex = [t for t in texts if t[0] == cls][: args.examples]
        if not ex:
            continue
        md.append(f"\n## {cls} ({sum(1 for t in texts if t[0] == cls)} requests)\n")
        for _, r, ref, ref_tokens, dup in ex:
            text = r.get("text") or ""
            md.append(f"\n**{r['tag']} {r['direction']} cap={r['max_tokens']} src_idx={r['src_idx']}** — "
                      f"out {r.get('n_output_tokens')} tok, ref {ref_tokens} tok, dup4 {dup:.2f}, "
                      f"finish={r.get('finish_reason')}\n")
            md.append(f"\n- output head: {text[:300]!r}\n- output tail: {text[-300:]!r}\n"
                      f"- reference head: {ref[:300]!r}\n")
    (TABLES / "runaway_examples.md").write_text("".join(md), encoding="utf-8")
    print(f"\nwrote {TABLES / 'runaway_summary.csv'}, runaway_requests.csv, runaway_examples.md")


if __name__ == "__main__":
    main()
