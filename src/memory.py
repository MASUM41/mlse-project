"""Experiment 2: memory model (arithmetic + measurement, section 4).

Weights bytes = n_params * bytes_per_param (+ overhead for group-wise 4-bit).
KV bytes/token = 2 * n_layers * n_kv_heads * head_dim * bytes_per_elem  (GQA!).
Per request = kv_bytes_per_token * (n_prompt_tok + n_output_tok), using MEASURED
token counts per language from Experiment 1.

Predicted max concurrency = kv_pool / kv_per_request.
Validation: parse vLLM's printed "GPU KV cache size" / "Maximum concurrency".
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import build_manifest, load_config, load_yaml, write_manifest, write_raw_csv  # noqa: E402

BYTES_PER_PARAM = {"bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5}
QUANT_OVERHEAD = {"bf16": 0.0, "fp16": 0.0, "fp8": 0.0, "int8": 0.0, "int4": 0.075}


def weights_bytes(params_b: float, quant: str) -> float:
    bpp = BYTES_PER_PARAM[quant]
    overhead = QUANT_OVERHEAD.get(quant, 0.0)
    return params_b * 1e9 * bpp * (1.0 + overhead)


def read_model_config(hf_id: str, local_dir: str | None = None) -> dict:
    """Read config.json (local dir or HF hub)."""
    import json as _json

    if local_dir and (Path(local_dir) / "config.json").exists():
        return _json.loads((Path(local_dir) / "config.json").read_text(encoding="utf-8"))
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(hf_id, "config.json")
    return _json.loads(Path(p).read_text(encoding="utf-8"))


def kv_bytes_per_token(cfg: dict, kv_dtype_bytes: int = 2) -> tuple[float, dict]:
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg.get("num_attention_heads")
    n_kv_heads = cfg.get("num_key_value_heads", n_heads)
    hidden = cfg["hidden_size"]
    head_dim = cfg.get("head_dim", hidden // n_heads if n_heads else None)
    per_token = 2 * n_layers * n_kv_heads * head_dim * kv_dtype_bytes
    detail = {
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
    }
    return per_token, detail


def predicted_concurrency(
    budget_gb: float,
    params_b: float,
    quant: str,
    kv_per_tok: float,
    n_prompt_tok: int,
    n_output_tok: int,
    activation_overhead_gb: float = 1.5,
    max_num_seqs: int | None = None,
) -> dict:
    """KV-limited concurrency, clamped to what the scheduler can actually run.

    `max_concurrency_kv` is the memory-only number; `max_concurrency` is capped
    by vLLM's max_num_seqs, and 0 when the weights do not fit at all.
    `binding` says which limit wins: weights | kv | scheduler.
    """
    budget = budget_gb * 1e9
    w = weights_bytes(params_b, quant)
    kv_pool = budget - w - activation_overhead_gb * 1e9
    fits = kv_pool > 0
    kv_req = kv_per_tok * (n_prompt_tok + n_output_tok)
    kv_conc = (kv_pool / kv_req) if (fits and kv_req > 0) else 0.0
    conc = kv_conc if max_num_seqs is None else min(kv_conc, max_num_seqs)
    if not fits:
        binding = "weights"
    elif max_num_seqs is not None and kv_conc >= max_num_seqs:
        binding = "scheduler"
    else:
        binding = "kv"
    return {
        "weights_gb": w / 1e9,
        "kv_pool_gb": max(kv_pool, 0) / 1e9,
        "kv_pool_tokens": max(kv_pool, 0) / kv_per_tok if kv_per_tok else 0,
        "kv_per_request_bytes": kv_req,
        "max_concurrency_kv": kv_conc,
        "max_concurrency": conc,
        "fits": fits,
        "binding": binding,
    }


def budget_gb_for(vram_gib: float, gpu_memory_utilization: float) -> float:
    """vLLM budgets total device memory (GiB) x utilization; return decimal GB."""
    return vram_gib * (1024 ** 3) * gpu_memory_utilization / 1e9


def validate_against_vllm(predicted_kv_tokens: float, log_text: str, tolerance: float) -> dict:
    """Sanity 10.3: predicted KV pool (tokens) vs vLLM's printed value."""
    parsed = parse_vllm_log(log_text)
    measured = parsed.get("kv_cache_tokens")
    if not measured:
        return {"status": "NO_LOG_LINE", **parsed}
    err = (predicted_kv_tokens - measured) / measured
    return {"status": "PASS" if abs(err) <= tolerance else "FAIL", "predicted_kv_tokens": predicted_kv_tokens,
            "measured_kv_tokens": measured, "rel_error": err, **parsed}


# vLLM startup log lines (CHECK wording in your version):
#   "GPU KV cache size: 123,456 tokens"
#   "Maximum concurrency for 4,096 tokens per request: 30.14x"
_KV_SIZE_RE = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")
_MAXCONC_RE = re.compile(
    r"Maximum concurrency for\s*([\d,]+)\s*tokens per request:\s*([\d.]+)x"
)


def parse_vllm_log(text: str) -> dict:
    kv = _KV_SIZE_RE.search(text)
    mc = _MAXCONC_RE.search(text)
    out: dict = {}
    if kv:
        out["kv_cache_tokens"] = int(kv.group(1).replace(",", ""))
    if mc:
        out["max_concurrency_for_tokens"] = int(mc.group(1).replace(",", ""))
        out["max_concurrency_x"] = float(mc.group(2))
    return out


def measured_token_lengths(tag: str = "opus100", tokenizer: str = "qwen2.5") -> dict:
    """Read per-language token stats from Exp 1 raw CSV.

    Returns {"eng_Latn": {...}, "guj_Gujr": {...}} with mean tokens/sentence
    and tokens/char, so the memory model uses MEASURED counts, not placeholders.
    """
    import pandas as pd

    path = SRC.parent / "results" / "raw" / f"tokenizers_{tag}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run Exp 1 first")
    df = pd.read_csv(path)
    df = df[df.tokenizer == tokenizer]
    out: dict = {}
    for lang in ("eng_Latn", "guj_Gujr"):
        sub = df[df.lang == lang]
        out[lang] = {
            "tok_per_sentence_mean": float(sub.n_tok.mean()),
            "tok_per_char_mean": float(sub.tok_per_char.mean()),
        }
    return out


def build_lengths(
    measured: dict,
    flores_sentence_chars: int = 200,
    prompt_prefix_tokens: int = 25,
    output_tokens_en: int = 40,
) -> dict:
    """Scale measured tok/char to a realistic FLORES-length prompt + fixed output.

    FLORES devtest sentences average ~200 characters. Gujarati output needs more
    tokens than English for the same content, so gu output scales by the measured
    gu/en token ratio.
    """
    ratio_gu_en = measured["guj_Gujr"]["tok_per_char_mean"] / measured["eng_Latn"]["tok_per_char_mean"]
    en_prompt = prompt_prefix_tokens + int(flores_sentence_chars * measured["eng_Latn"]["tok_per_char_mean"])
    gu_prompt = prompt_prefix_tokens + int(flores_sentence_chars * measured["guj_Gujr"]["tok_per_char_mean"])
    return {
        "eng_Latn": {"prompt": en_prompt, "out": output_tokens_en},
        "guj_Gujr": {"prompt": gu_prompt, "out": int(round(output_tokens_en * ratio_gu_en))},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang-tokens", default=None, help="json {en:{prompt,out},gu:{prompt,out}}")
    ap.add_argument("--log", default=None, help="vLLM log file to parse for validation")
    ap.add_argument("--tokenizer", default="qwen2.5", help="tokenizer for measured lengths")
    ap.add_argument("--corpus-tag", default=None, help="Exp 1 tag to read")
    ap.add_argument("--vram-gib", type=float, default=None,
                    help="total device memory in GiB (default: nvidia-smi, else config vram_gb)")
    ap.add_argument("--activation-gb", type=float, default=1.5,
                    help="non-KV runtime overhead (activations, CUDA graphs); calibrate with --log")
    ap.add_argument("--validate-model", default=None, help="grid id whose vLLM --log to validate, e.g. qwen2.5-7b")
    ap.add_argument("--validate-quant", default="bf16")
    args = ap.parse_args()

    exp_cfg = load_config("experiments")
    models_cfg = load_yaml(SRC.parent / "configs" / "models.yaml")
    vcfg = exp_cfg["serving"]["vllm"]
    vram = args.vram_gib
    if vram is None:
        from utils import gpu_info

        g = gpu_info()
        vram = (g[0]["memory_total_mib"] / 1024) if g and g[0].get("memory_total_mib") else exp_cfg["gpus"]["rtx_4090"]["vram_gb"]
    budget_gb = budget_gb_for(vram, vcfg["gpu_memory_utilization"])
    max_num_seqs = vcfg.get("max_num_seqs")
    print(f"budget: {vram:.2f} GiB x {vcfg['gpu_memory_utilization']} = {budget_gb:.2f} GB, max_num_seqs={max_num_seqs}")

    # Measured workload lengths (from Exp 1). Fall back to placeholder if missing.
    if args.lang_tokens:
        lengths = json.loads(Path(args.lang_tokens).read_text())
        length_source = "explicit"
    else:
        try:
            if args.corpus_tag is None:
                from utils import best_corpus_tag

                args.corpus_tag = best_corpus_tag()
            measured = measured_token_lengths(args.corpus_tag, args.tokenizer)
            lengths = build_lengths(measured)
            length_source = f"measured:{args.corpus_tag}/{args.tokenizer}"
            print(f"using measured lengths: {lengths}")
        except Exception as e:  # noqa: BLE001
            print(f"measured lengths unavailable ({e}); using placeholder", file=sys.stderr)
            lengths = {"eng_Latn": {"prompt": 20, "out": 40}, "guj_Gujr": {"prompt": 65, "out": 90}}
            length_source = "placeholder"

    rows = []
    for grid in models_cfg["grid_sizes"]:
        m = models_cfg["models"][grid]
        try:
            cfg = read_model_config(m["hf_id"])
        except Exception as e:  # noqa: BLE001
            print(f"[SKIP] {grid}: {e}", file=sys.stderr)
            continue
        kv_tok, detail = kv_bytes_per_token(cfg)
        for quant in ["bf16", "fp8", "int8", "int4"]:
            for lang, L in lengths.items():
                res = predicted_concurrency(
                    budget_gb, m["params_b"], quant, kv_tok, L["prompt"], L["out"],
                    activation_overhead_gb=args.activation_gb, max_num_seqs=max_num_seqs,
                )
                rows.append(
                    {
                        "model": grid,
                        "params_b": m["params_b"],
                        "quant": quant,
                        **detail,
                        "lang": lang,
                        "n_prompt_tok": L["prompt"],
                        "n_output_tok": L["out"],
                        "kv_bytes_per_token": kv_tok,
                        "budget_gb": budget_gb,
                        **res,
                    }
                )

    write_raw_csv("memory_model", rows)
    man = build_manifest(
        "exp2_memory", budget_gb=budget_gb, lengths=lengths, length_source=length_source
    )
    write_manifest("exp2_memory", man)

    if args.log:
        text = Path(args.log).read_text(encoding="utf-8", errors="ignore")
        tol = load_config("thresholds")["memory"]["memory_model_tolerance"]
        hit = [r for r in rows if r["model"] == args.validate_model and r["quant"] == args.validate_quant]
        if hit:
            v = validate_against_vllm(hit[0]["kv_pool_tokens"], text, tol)
            v.update(model=args.validate_model, quant=args.validate_quant, budget_gb=budget_gb,
                     activation_gb=args.activation_gb)
            print("KV validation:", v)
            write_raw_csv(f"memory_validation_{args.validate_model}_{args.validate_quant}", [v])
        else:
            print("parsed vLLM KV info:", parse_vllm_log(text), "(pass --validate-model to compare)")

    print(f"wrote results/raw/memory_model.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
