"""Build calibration sets for INT4 quantization and the H5 ablation (section 8).

Each set is packed into fixed-length samples of exactly `max_seq_tokens`
tokens, so en / gu / mix hold the SAME number of tokens by construction
(default 128 x 2048 = 262,144). Documents are concatenated with a newline and
cut at token boundaries, which is the standard GPTQ calibration format.

Sources (never the reported test data: FLORES devtest / Belebele are excluded)
  wikipedia   wikimedia/wikipedia 20231101.{en,gu}, streamed (ungated)  [default]
  flores_dev  FLORES dev split (needs FLORES access; ~997 sentences, too small
              for the full budget in English -> set shrinks, recorded)
  opus100     the old OPUS-100 pool (≈6k tokens; for comparison only)

Writes data/processed/calib_{en,gu,mix}.jsonl ({"text": ...} per sample) and
data/processed/calib_report.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import build_manifest, load_config, write_manifest  # noqa: E402

ROOT = SRC.parent
WIKI = {"en": "20231101.en", "gu": "20231101.gu"}


def iter_source(source: str, lang: str, seed: int):
    """Yield raw documents for a language."""
    if source == "wikipedia":
        from datasets import load_dataset

        ds = load_dataset("wikimedia/wikipedia", WIKI[lang], split="train", streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=10_000)
        for row in ds:
            if len(row["text"]) > 200:
                yield row["text"]
    elif source in ("flores_dev", "opus100"):
        sub, fname = ("flores", f"dev_{lang}.txt") if source == "flores_dev" else ("opus100", f"devtest_{lang}.txt")
        p = ROOT / "data" / "processed" / sub / fname
        if not p.exists():
            raise SystemExit(f"missing {p}")
        lines = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        random.Random(seed).shuffle(lines)
        yield from lines
    else:
        raise ValueError(source)


def pack(docs, tok, n_samples: int, seq_len: int) -> list[list[int]]:
    """Concatenate docs (newline-separated) and cut into n_samples x seq_len ids."""
    nl = tok("\n", add_special_tokens=False).input_ids
    buf: list[int] = []
    out: list[list[int]] = []
    for d in docs:
        buf += tok(d, add_special_tokens=False).input_ids + nl
        while len(buf) >= seq_len and len(out) < n_samples:
            out.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(out) >= n_samples:
            break
    return out


def main() -> None:
    cfg = load_config("experiments")["data"]["calibration"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="wikipedia", choices=["wikipedia", "flores_dev", "opus100"])
    ap.add_argument("--token-budget", type=int, default=cfg["token_budget"])
    ap.add_argument("--max-seq-tokens", type=int, default=cfg["max_seq_tokens"])
    ap.add_argument("--seed", type=int, default=cfg["seed"])
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    n_samples = max(1, args.token_budget // args.max_seq_tokens)
    sets = {lang: pack(iter_source(args.source, lang, args.seed), tok, n_samples, args.max_seq_tokens)
            for lang in ("en", "gu")}

    # Equal tokens: if a source ran short, shrink every set to the smallest.
    n = min(len(s) for s in sets.values())
    if n == 0:
        raise SystemExit("source produced no full-length samples; lower --max-seq-tokens or change --source")
    sets = {k: v[:n] for k, v in sets.items()}
    half = n // 2
    sets["mix"] = sets["en"][:half] + sets["gu"][: n - half]
    random.Random(args.seed).shuffle(sets["mix"])

    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"source": args.source, "tokenizer": args.tokenizer, "seed": args.seed,
              "max_seq_tokens": args.max_seq_tokens, "token_budget": args.token_budget,
              "samples_per_set": n, "tokens_per_set": n * args.max_seq_tokens,
              "budget_shortfall": args.token_budget - n * args.max_seq_tokens}
    for k, samples in sets.items():
        texts = [tok.decode(s) for s in samples]
        (out_dir / f"calib_{k}.jsonl").write_text(
            "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in texts), encoding="utf-8")
        report[f"calib_{k}"] = {"samples": len(samples), "tokens": sum(map(len, samples))}

    (out_dir / "calib_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_manifest("calibration_sets", build_manifest("calibration_sets", **report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
