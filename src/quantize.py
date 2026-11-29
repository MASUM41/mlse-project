"""Quantization (section 6): FP8, INT8 (W8A16), INT4 (W4A16 AWQ/GPTQ) via
llmcompressor, producing checkpoints vLLM loads directly.

Do NOT mix GGUF/llama.cpp with vLLM results. One library only.

Runs inside WSL2 (GPU). Example:
    python src/quantize.py --model Qwen/Qwen2.5-7B --method int4_w4a16_group128 \
        --calib data/processed/calib_gu.jsonl --out models/qwen2.5-7b-int4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import build_manifest, write_manifest  # noqa: E402

RECIPES = {
    "fp8": "FP8_DYNAMIC",
    "int8_w8a16": "INT8_W8A16",
    "int4_w4a16_group128": "W4A16_GROUP128",
}


def load_calibration(path: str, tokenizer, max_seq_tokens: int = 2048, max_samples: int | None = None) -> list[str]:
    """Load calibration text. jsonl with a 'text' field, or plain .txt lines."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"calibration file not found: {p}")
    if p.suffix == ".jsonl":
        texts = [json.loads(line)["text"] for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        texts = [t for t in p.read_text(encoding="utf-8").splitlines() if t.strip()]
    if max_samples:
        texts = texts[:max_samples]
    return texts


def build_recipe(method: str, group_size: int = 128):
    """Return an llmcompressor recipe object for the given method.

    CHECK: llmcompressor API names change; verify on the lab PC.
    """
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier

    if method == "fp8":
        return QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])
    if method == "int8_w8a16":
        return QuantizationModifier(
            targets="Linear", scheme="W8A16", ignore=["lm_head"]
        )
    if method == "int4_w4a16_group128":
        # GPTQ is robust when no AWQ path is available; group_size=128.
        return GPTQModifier(
            targets="Linear", scheme="W4A16", ignore=["lm_head"], group_size=group_size
        )
    raise ValueError(f"unknown method: {method}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True, choices=list(RECIPES))
    ap.add_argument("--calib", default=None, help="calibration jsonl/txt (required for int4)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--max-seq-tokens", type=int, default=2048)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"loading {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto", trust_remote_code=True
    )

    recipe = build_recipe(args.method, args.group_size)

    calib_texts = None
    if args.method == "int4_w4a16_group128" or args.calib:
        if not args.calib:
            raise SystemExit("--calib is required for data-free? no: provide calibration for int4")
        calib_texts = load_calibration(args.calib, tok, args.max_seq_tokens, args.max_samples)
        print(f"calibration samples: {len(calib_texts)}")

    from llmcompressor import oneshot

    def tokenize(sample):
        return tok(sample, padding=False, max_length=args.max_seq_tokens, truncation=True)

    oneshot_kwargs = dict(model=model, recipe=recipe, output_dir=args.out, num_calibration_samples=len(calib_texts) if calib_texts else 0)
    if calib_texts:
        ds = [{"text": t} for t in calib_texts]
        oneshot(**oneshot_kwargs, dataset=ds, tokenize=tokenize)
    else:
        oneshot(**oneshot_kwargs)

    tok.save_pretrained(args.out)
    man = build_manifest(
        "quantize", model=args.model, method=args.method, out=args.out,
        calib=args.calib, group_size=args.group_size, seed=args.seed,
        n_calib=len(calib_texts) if calib_texts else 0,
    )
    write_manifest(f"quantize_{Path(args.out).name}", man)
    print(f"saved quantized model to {args.out}")


if __name__ == "__main__":
    main()
