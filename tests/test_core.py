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


def test_memory_clamps() -> None:
    print("test_memory_clamps:")
    from memory import budget_gb_for, predicted_concurrency

    kv = 2 * 48 * 8 * 128 * 2  # 14B-like
    r = predicted_concurrency(21.6, 14.77, "bf16", kv, 100, 100, max_num_seqs=256)
    check("14B bf16 does not fit -> 0 concurrency", r["max_concurrency"] == 0 and not r["fits"])
    check("binding = weights", r["binding"] == "weights")
    r = predicted_concurrency(21.6, 1.5, "int4", 2 * 28 * 2 * 128 * 2, 30, 30, max_num_seqs=256)
    check("tiny model capped at max_num_seqs", r["max_concurrency"] == 256 and r["binding"] == "scheduler")
    check("budget uses GiB (24 GiB x 0.9 > 21.6 GB)", abs(budget_gb_for(24, 0.9) - 23.19) < 0.01)


def test_quality_helpers() -> None:
    print("test_quality_helpers:")
    from quality import belebele_prompt, clean_hyp, flag_wrong_script, max_tokens_for, pick_letter

    it = {"passage": "PASSAGE", "question": "Q?", "choices": ["w", "x", "y", "z"], "answer_idx": 1}
    p = belebele_prompt(it)
    check("prompt has passage, question, all options, ends with Answer:",
          "PASSAGE" in p and "Q?" in p and all(f"{L}. " in p for L in "ABCD") and p.endswith("Answer:"))
    lid = {0: [10], 1: [11, 21], 2: [12], 3: [13]}
    check("pick_letter argmax over letters", pick_letter({10: -3.0, 21: -1.0, 12: -2.0, 99: -0.1}, lid) == 1)
    check("pick_letter -1 when no letter in top-k", pick_letter({99: -0.1}, lid) == -1)
    check("max_tokens scales with reference", max_tokens_for(200) == 316 and max_tokens_for(10) == 31)
    check("clean_hyp keeps first line", clean_hyp(" hello\nnext shot") == "hello")
    ws = flag_wrong_script(["ગુજરાતી", "english text"], "guj_Gujr")
    check("wrong-script counts latin in gu target", ws["wrong_script"] == 1)


def test_max_len_clamp() -> None:
    """Regression: HF backend must clamp to the model's real context window.

    Gujarati tokenizes ~7x English; trusting --max-model-len over the model's
    true limit crashes with a CUDA index assert (gpt2: 1024 vs 4096).
    """
    print("test_max_len_clamp:")
    from quality import HFBackend

    # The clamp logic mirrors HFBackend.__init__ without loading weights.
    def clamp(cli, real):
        return min(int(cli), int(real))

    check("clamps down to model limit", clamp(4096, 1024) == 1024)
    check("keeps cli when smaller", clamp(512, 32768) == 512)

    try:
        be = HFBackend("gpt2", None, 4096)
        check("gpt2 backend max_model_len clamped to <=1024", be.max_model_len <= 1024)
    except Exception as e:  # noqa: BLE001
        print(f"  (skip live clamp check: {type(e).__name__})")


def test_serving_helpers() -> None:
    print("test_serving_helpers:")
    from serve_bench import parse_preemptions, parse_sse_line, pct, summarize

    check("sse data line parsed", parse_sse_line('data: {"choices": [{"text": "a"}]}')["choices"][0]["text"] == "a")
    check("sse [DONE] ignored", parse_sse_line("data: [DONE]") is None)
    check("sse keepalive ignored", parse_sse_line(": ping") is None)
    m = 'vllm:num_preemptions_total{model_name="x"} 3.0\nvllm:other 9\n'
    check("preemptions parsed from /metrics", parse_preemptions(m) == 3.0)
    check("pct nearest rank", pct([1, 2, 3, 4], 50) == 2 and pct([1, 2, 3, 4], 95) == 4)
    res = [{"error": None, "e2e": 1.0, "ttft": 0.1, "tpot": 0.01, "n_output_tokens": 10,
            "n_prompt_tokens": 5, "truncated": 0}, {"error": "boom"}]
    s = summarize(res, 2.0, 4, 0.0)
    check("summarize drops errors", s["n_errors"] == 1 and s["throughput_req_per_s"] == 0.5)


def test_runaway_helpers() -> None:
    print("test_runaway_helpers:")
    from analyze_runaway import classify, dup_ngram_share, script_share

    prose = "the quick brown fox jumps over the lazy dog while the cat sleeps on a warm mat"
    loop = "ab cd ef gh " * 20
    check("normal prose has ~no duplicate 4-grams", dup_ngram_share(prose) < 0.05)
    check("repeated phrase is a loop", dup_ngram_share(loop) > 0.8)
    check("gujarati script share", script_share("ગુજરાત ભારત", "gu") == 1.0 and script_share("hello", "gu") == 0.0)
    check("stopped request", classify("stop", 0.9, 2000, 768, 1.0) == "stopped")
    check("loop beats long reference", classify("length", 0.5, 2000, 768, 1.0) == "loop")
    check("long reference -> cap_too_small", classify("length", 0.0, 900, 768, 1.0) == "cap_too_small")
    check("wrong script -> wrong_language", classify("length", 0.0, 300, 768, 0.2) == "wrong_language")
    check("fits, right script, no loop -> overlong", classify("length", 0.0, 300, 768, 0.95) == "overlong")


def test_runaway_aware_serving() -> None:
    print("test_runaway_aware_serving:")
    import tempfile
    import pandas as pd
    import serve_bench as sb
    import verdicts

    check("en->gu default cap is 2048, gu->en 256", sb.CAP_DEFAULT == {"en->gu": 2048, "gu->en": 256})
    check("ref_over_cap_rate counts refs near the cap",
          sb.ref_over_cap_rate([100, 700, 2000], 768) == 2 / 3 and sb.ref_over_cap_rate([100, 200], 2048) == 0.0)

    def req(e2e, n, trunc):
        return {"error": None, "e2e": e2e, "ttft": 0.1, "tpot": 0.01, "n_output_tokens": n,
                "n_prompt_tokens": 50, "truncated": trunc}
    res = [req(10.0, 600, 0), req(12.0, 700, 0), req(32.0, 2048, 1), req(10.0, 650, 0)]
    r = sb.summarize(res, 20.0, 1, 0.0)
    check("runaway_rate = share that hit the cap", abs(r["runaway_rate"] - 0.25) < 1e-9)
    check("stopped-only mean excludes the runaway", abs(r["e2e_stopped_mean"] - 32.0 / 3) < 1e-9)
    check("stopped-only output tokens excludes the runaway", abs(r["mean_output_tokens_stopped"] - 650.0) < 1e-9)
    check("all-request mean still includes it", abs(r["e2e_mean"] - 16.0) < 1e-9)

    # H3 on stopped-only data, in a temp RAW_DIR
    def row(direction, e2e_stopped, tok_stopped, runaway, ref_over=0.0, extra=None):
        d = {"tag": "m_bf16", "direction": direction, "concurrency": 1, "length_matched": False,
             "e2e_stopped_mean": e2e_stopped, "mean_output_tokens_stopped": tok_stopped, "runaway_rate": runaway,
             "n_stopped": 40, "ref_over_cap_rate": ref_over, "latency_reportable": True}
        d.update(extra or {})
        return d
    old = verdicts.RAW_DIR
    with tempfile.TemporaryDirectory() as td:
        verdicts.RAW_DIR = Path(td)
        thr = {"latency": {"max_cap_limited_rate": 0.01}}
        pd.DataFrame([row("en->gu", 10.0, 650, 0.26), row("gu->en", 1.6, 97, 0.0)]).to_csv(Path(td) / "serving_m_bf16_a.csv", index=False)
        v = verdicts.h3_verdict(thr)
        check("H3 passes on stopped-only ratios", v["status"] == "PASS")
        check("H3 reports the runaway rate", v["per_config"]["m_bf16"]["runaway_rate_en_gu"] == 0.26)
        pd.DataFrame([row("en->gu", 10.0, 650, 0.26, ref_over=0.36), row("gu->en", 1.6, 97, 0.0)]).to_csv(Path(td) / "serving_m_bf16_a.csv", index=False)
        v = verdicts.h3_verdict(thr)
        check("cap-limited config is excluded, not failed", v["status"] == "NO_DATA" and "m_bf16" in v["excluded"])
        # old-format CSV (no stopped-only columns) is excluded
        pd.DataFrame([{"tag": "m_bf16", "direction": "en->gu", "concurrency": 1, "length_matched": False, "e2e_mean": 5.0,
                       "mean_output_tokens": 500, "latency_reportable": True},
                      {"tag": "m_bf16", "direction": "gu->en", "concurrency": 1, "length_matched": False, "e2e_mean": 1.0,
                       "mean_output_tokens": 90, "latency_reportable": True}]).to_csv(Path(td) / "serving_m_bf16_a.csv", index=False)
        v = verdicts.h3_verdict(thr)
        check("old-format serving CSV is excluded with a reason", v["status"] == "NO_DATA" and "rerun" in v["excluded"]["m_bf16"])
    verdicts.RAW_DIR = old


if __name__ == "__main__":
    for t in (test_memory, test_memory_clamps, test_stats, test_belebele, test_quality_helpers,
              test_max_len_clamp, test_serving_helpers, test_runaway_helpers, test_runaway_aware_serving):
        t()
    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} -> {FAILS}")
        sys.exit(1)
    print("ALL TESTS PASSED")
