"""Experiment 4: quality metrics (section 6).

Metric A: bits per byte (BPB), teacher-forced, byte-normalized (never per-token
          across languages). Handles BOS (sanity 10.4).
Metric B: translation chrF++ (word_order=2), en<->gu, 3-shot from dev, greedy.
          Flags wrong-script / untranslated outputs (chrF alone misses this).
Metric C: Belebele accuracy via log-likelihood of the answer letter (chance 0.25).

Runs on GPU (transformers) for HF models; vLLM prompt_logprobs is an alternative
for BPB. This module prefers transformers so BPB and chrF share one code path.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import (  # noqa: E402
    build_manifest,
    load_config,
    write_manifest,
    write_raw_json,
)


# ---------------------------------------------------------------------------
# Metric A: bits per byte
# ---------------------------------------------------------------------------
def bits_per_byte(model, tok, texts: list[str], device: str = "cuda", add_bos: bool = True) -> float:
    import torch
    import torch.nn.functional as F

    nll = 0.0
    nbytes = 0
    model.eval()
    for t in texts:
        enc = tok(t, return_tensors="pt", add_special_tokens=False)
        ids = enc.input_ids.to(device)
        if add_bos and tok.bos_token_id is not None:
            bos = torch.tensor([[tok.bos_token_id]], device=device)
            ids = torch.cat([bos, ids], dim=1)
        with torch.no_grad():
            logits = model(ids).logits[0, :-1].float()
            targets = ids[0, 1:]
            nll += F.cross_entropy(logits, targets, reduction="sum").item()
        nbytes += len(t.encode("utf-8"))
    return nll / (math.log(2) * nbytes)


# ---------------------------------------------------------------------------
# Metric B: chrF++ translation
# ---------------------------------------------------------------------------
def build_prompt(template: str, src: str, shots: list[tuple[str, str]] | None = None) -> str:
    prefix = ""
    if shots:
        for s, t in shots:
            prefix += template.format(src=s) + " " + t + "\n\n"
    return prefix + template.format(src=src)


def chrf_score(hyps: list[str], refs: list[str], word_order: int = 2) -> float:
    import sacrebleu

    return sacrebleu.corpus_chrf(
        hyps, [refs], word_order=word_order
    ).score


def is_gujarati(text: str) -> bool:
    """Heuristic: majority of letters in Gujarati Unicode block U+0A80..U+0AFF."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    gu = sum(1 for c in letters if 0x0A80 <= ord(c) <= 0x0AFF)
    return gu / len(letters) > 0.5


def is_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    lat = sum(1 for c in letters if "a" <= c.lower() <= "z")
    return lat / len(letters) > 0.5


def flag_wrong_script(hyps: list[str], target_lang: str) -> dict:
    if target_lang == "guj_Gujr":
        bad = [h for h in hyps if not is_gujarati(h)]
    else:
        bad = [h for h in hyps if not is_latin(h)]
    return {"wrong_script": len(bad), "total": len(hyps), "rate": len(bad) / max(len(hyps), 1)}


# ---------------------------------------------------------------------------
# Metric C: Belebele (log-likelihood of answer letter)
# ---------------------------------------------------------------------------
def belebele_loglik_accuracy(model, tok, items: list[dict], device: str = "cuda") -> float:
    """items: [{question, choices:[...4], answer_idx}]. Score log P(letter|ctx)."""
    import torch
    import torch.nn.functional as F

    letters = ["A", "B", "C", "D"]
    correct = 0
    model.eval()
    for it in items:
        ctx = it["question"]
        choice_strs = [f" {ctx}\nAnswer: {letters[i]}" for i in range(4)]
        enc = tok(choice_strs, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            scores = []
            for i in range(4):
                ids = enc.input_ids[i]
                lp = F.log_softmax(logits[i, :-1].float(), dim=-1)
                tgt = ids[1:]
                scores.append(lp[torch.arange(len(tgt)), tgt].sum().item())
        pred = int(max(range(4), key=lambda i: scores[i]))
        correct += int(pred == it["answer_idx"])
    return correct / max(len(items), 1)


# ---------------------------------------------------------------------------
# Orchestration (grid runner built in scripts/04; this exposes functions)
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="hf id or local path")
    ap.add_argument("--quant", default="bf16")
    ap.add_argument("--metrics", nargs="+", default=["bpb", "chrf", "belebele"])
    ap.add_argument("--max-sentences", type=int, default=None)
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    load_config("experiments")
    print(
        "quality.py is a library; the grid is driven by scripts/04_quality_grid.sh.\n"
        f"model={args.model} quant={args.quant} metrics={args.metrics}"
    )
    man = build_manifest("exp4_quality", model=args.model, quant=args.quant, metrics=args.metrics)
    write_manifest(f"exp4_quality_{args.model.split('/')[-1]}_{args.quant}", man)
    if args.out:
        write_raw_json(args.out, {"model": args.model, "quant": args.quant, "manifest": man})


if __name__ == "__main__":
    main()
