"""Quantization (section 6): FP8 / INT8 (W8A16) / INT4 (W4A16 GPTQ g128) with
llmcompressor -> compressed-tensors checkpoints that vLLM loads directly.

One library only; never mix GGUF/llama.cpp into the vLLM comparison.

  fp8    FP8_DYNAMIC  weights FP8 per-channel, activations FP8 per-token. Data-free.
  int8   W8A16        round-to-nearest INT8 weights. Data-free.
  int4   W4A16 GPTQ   group 128. Needs calibration (build_calibration.py).

Models larger than ~80% of VRAM in BF16 (14B = 29.5 GB) are loaded on CPU and
llmcompressor onloads one layer at a time; needs ~32 GB system RAM.

Runs in WSL2:
  python src/quantize.py --model Qwen/Qwen2.5-7B --quant int4 --calib data/processed/calib_mix.jsonl \
      --out models/qwen2.5-7b-int4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import build_manifest, set_seed, sha256_file, write_manifest  # noqa: E402

ALIASES = {"fp8": "fp8", "int8": "int8_w8a16", "int8_w8a16": "int8_w8a16",
           "int4": "int4_w4a16_group128", "int4_w4a16_group128": "int4_w4a16_group128"}
NEEDS_CALIB = {"int4_w4a16_group128"}


def build_recipe(method: str, group_size: int = 128):
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier

    if method == "fp8":
        return QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])
    if method == "int8_w8a16":
        return QuantizationModifier(targets="Linear", scheme="W8A16", ignore=["lm_head"])
    if method == "int4_w4a16_group128":
        if group_size != 128:
            raise ValueError("preset W4A16 is group 128; edit the recipe for other sizes")
        return GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
    raise ValueError(f"unknown method: {method}")


def load_calibration(path: str, tok, max_seq_tokens: int, max_samples: int | None):
    """jsonl {"text"} -> datasets.Dataset of input_ids/attention_mask (pre-tokenised)."""
    from datasets import Dataset

    p = Path(path)
    if not p.exists():
        raise SystemExit(f"calibration file not found: {p} (run src/build_calibration.py)")
    texts = [json.loads(x)["text"] for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    if max_samples:
        texts = texts[:max_samples]
    enc = tok(texts, add_special_tokens=False, truncation=True, max_length=max_seq_tokens)
    return Dataset.from_dict({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}), len(texts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant", "--method", dest="quant", required=True, choices=sorted(ALIASES))
    ap.add_argument("--calib", default=None, help="calibration jsonl (required for int4)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--max-seq-tokens", type=int, default=2048)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    method = ALIASES[args.quant]
    out = Path(args.out)
    if (out / "config.json").exists() and not args.force:
        print(f"[skip] {out} already quantized (use --force)")
        return
    if method in NEEDS_CALIB and not args.calib:
        raise SystemExit(f"{method} needs --calib")
    set_seed(args.seed)

    import torch
    from llmcompressor import oneshot
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    # BF16 size from the config: per layer q/o (h*h each) + k/v (h*kv_dim each) + 3 MLP mats
    h, L, v = cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size
    n_heads = cfg.num_attention_heads
    kv_dim = getattr(cfg, "num_key_value_heads", n_heads) * (h // n_heads)
    inter = getattr(cfg, "intermediate_size", 4 * h)
    per_layer = 2 * h * h + 2 * h * kv_dim + 3 * h * inter
    emb = v * h * (1 if getattr(cfg, "tie_word_embeddings", False) else 2)
    est_gb = 2 * (L * per_layer + emb) / 1e9
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
    load_kw: dict = {"device_map": "auto"}
    if est_gb >= 0.8 * vram_gb:
        # Too big for the GPU alone (e.g. 14B bf16 = 29.5 GB). Loading it all on the CPU needs
        # nearly all system RAM; instead split it: ~60% of VRAM on the GPU, the rest on the CPU
        # (accelerate offload; llmcompressor onloads layer by layer), capped below system RAM.
        mem_gib = int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal")) / 1024 / 1024)
        load_kw["max_memory"] = {0: f"{int(vram_gb * 0.6)}GiB", "cpu": f"{max(mem_gib - 8, 8)}GiB"}
    print(f"loading {args.model} (~{est_gb:.1f} GB bf16, vram {vram_gb:.1f} GB, {load_kw})")
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", trust_remote_code=True, **load_kw)

    kwargs = dict(model=model, recipe=build_recipe(method, args.group_size))
    n_calib = 0
    if method in NEEDS_CALIB:
        ds, n_calib = load_calibration(args.calib, tok, args.max_seq_tokens, args.max_samples)
        kwargs.update(dataset=ds, max_seq_length=args.max_seq_tokens, num_calibration_samples=n_calib)
        print(f"calibration: {n_calib} samples x <= {args.max_seq_tokens} tokens from {args.calib}")
    oneshot(**kwargs)

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)
    elapsed = time.perf_counter() - t0

    size_gb = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9
    man = build_manifest(
        "quantize", model=args.model, method=method, out=str(out), calib=args.calib,
        calib_sha256=sha256_file(args.calib) if args.calib else None, n_calib=n_calib,
        group_size=args.group_size, seed=args.seed, checkpoint_gb=size_gb, seconds=elapsed,
    )
    write_manifest(f"quantize_{out.name}", man)
    print(f"saved {out} ({size_gb:.2f} GB on disk, {elapsed / 60:.1f} min)")


if __name__ == "__main__":
    main()
