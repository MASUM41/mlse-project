"""Unit tests for the stats/memory/belebele core (run: python tests/test_core.py).

No pytest dependency: executes with plain Python so it works on any machine.
Exit code 0 = all pass, 1 = failures.
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

FAILS = []


def check(name: str, cond: bool) -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        FAILS.append(name)


def test_memory() -> None:
    print("test_memory:")
    from memory import kv_bytes_per_token, predicted_concurrency, weights_bytes, parse_vllm_log

    # weights: bf16 doubles int8; int4 halves int8 (+7.5% overhead)
    bf16 = weights_bytes(7.0, "bf16")
    int8 = weights_bytes(7.0, "int8")
    int4 = weights_bytes(7.0, "int4")
    check("bf16 weights == 2x int8", abs(bf16 - 2 * int8) < 1e3)
    check("int4 < int8 (with overhead)", int4 < int8)

    # KV: GQA formula uses kv_heads, not attention heads
    cfg = {"num_hidden_layers": 28, "num_attention_heads": 28, "num_key_value_heads": 4, "hidden_size": 3584}
    kv, d = kv_bytes_per_token(cfg, kv_dtype_bytes=2)
    expected = 2 * 28 * 4 * (3584 // 28) * 2
    check("kv_bytes_per_token matches formula", kv == expected)
    check("head_dim derived = 128", d["head_dim"] == 128)

    # concurrency decreases as tokens increase
    a = predicted_concurrency(24 * 0.9, 7.0, "bf16", kv, 72, 40)["max_concurrency"]
    b = predicted_concurrency(24 * 0.9, 7.0, "bf16", kv, 294, 226)["max_concurrency"]
    check("more tokens -> fewer concurrent", a > b)

    # vLLM log parser
    parsed = parse_vllm_log("GPU KV cache size: 123,456 tokens\nMaximum concurrency for 4,096 tokens per request: 30.14x")
    check("parse kv tokens", parsed.get("kv_cache_tokens") == 123456)
    check("parse max concurrency", parsed.get("max_concurrency_x") == 30.14)


def test_stats() -> None:
    print("test_stats:")
    import numpy as np

    from stats import paired_bootstrap_ci, paired_bootstrap_gap, relative_drop

    rng = np.random.default_rng(0)
    base = rng.normal(40, 5, 500)
    cand = base - 2.0  # constant drop
    ci = paired_bootstrap_ci(base, cand, n_resamples=500, higher_is_better=True, seed=1)
    check("CI brackets the true drop (-2)", ci.ci_low <= -2.0 <= ci.ci_high)

    # gu degrades more than en -> gap CI low > 0
    gap = paired_bootstrap_gap(
        base, base - rng.normal(3.0, 1, 500),
        base, base - rng.normal(1.0, 1, 500),
        n_resamples=500, seed=1,
    )
    check("H4 gap supports gu-worse", gap["supports_gu_worse"])

    check("relative_drop positive on degradation", relative_drop(40.0, 38.0) > 0)


def test_belebele() -> None:
    print("test_belebele:")
    from belebele import parse_row, format_prompt

    row = {
        "flores_passage": "passage",
        "question": "q?",
        "mc_answer1": "a", "mc_answer2": "b", "mc_answer3": "c", "mc_answer4": "d",
        "correct_answer_num": "3",
    }
    it = parse_row(row)
    check("answer_idx is 0-based", it["answer_idx"] == 2)
    check("4 choices", len(it["choices"]) == 4)
    check("prompt ctx non-empty", len(format_prompt(it, with_choices=False)) > 0)


def test_length_matched() -> None:
    print("test_length_matched:")
    # char-level fallback path (no tokenizer) should still return n items
    from serve_bench import _build_length_matched

    lines = ["hello world", "another sentence here"]
    out = _build_length_matched(lines, "not-a-real-tokenizer-xyz", 32, "eng", 4)
    check("returns n items", len(out) == 4)
    check("items non-empty", all(len(x) > 0 for x in out))


if __name__ == "__main__":
    for t in (test_memory, test_stats, test_belebele, test_length_matched):
        t()
    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} -> {FAILS}")
        sys.exit(1)
    print("ALL TESTS PASSED")
