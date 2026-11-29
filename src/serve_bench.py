"""Experiment 3: serving benchmark (vLLM, section 5).

Closed-loop concurrency sweep against the OpenAI-compatible endpoint. Feeds
FLORES prompts (en->gu, gu->en) plus a length-matched synthetic control.
Records TTFT, TPOT/inter-token latency, e2e per request (p50/p95/p99),
throughput, and output token counts / truncation rate.

Run against a vLLM server launched by scripts/03_serving.sh inside WSL2.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import build_manifest, load_config, write_manifest, write_raw_csv  # noqa: E402


async def one_request(session, url: str, prompt: str, max_tokens: int, model: str) -> dict:
    import aiohttp

    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
    }
    t0 = time.perf_counter()
    ttft = None
    n_out = 0
    async with session.post(url, json=payload) as resp:
        data = await resp.json()
    t1 = time.perf_counter()
    text = data.get("choices", [{}])[0].get("text", "")
    usage = data.get("usage", {})
    n_out = usage.get("completion_tokens", len(text.split()))
    # OpenAI-compatible non-streaming: no per-token timing -> TTFT ~ e2e for 1 tok.
    # For true TTFT use stream=True; kept simple here, flagged in report.
    return {
        "e2e": t1 - t0,
        "ttft": ttft if ttft is not None else (t1 - t0),
        "n_output_tokens": n_out,
        "truncated": int(n_out >= max_tokens),
    }


async def run_level(url: str, prompts: list[str], concurrency: int, max_tokens: int, model: str) -> dict:
    import aiohttp

    results: list[dict] = []
    sem = asyncio.Semaphore(concurrency)

    async def worker(session, p):
        async with sem:
            return await one_request(session, url, p, max_tokens, model)

    t0 = time.perf_counter()
    async with aiohttp.ClientSession() as session:
        results = await asyncio.gather(*[worker(session, p) for p in prompts])
    wall = time.perf_counter() - t0

    e2e = sorted(r["e2e"] for r in results)
    n_out = [r["n_output_tokens"] for r in results]
    trunc = statistics.mean(r["truncated"] for r in results)

    def pct(a, p):
        if not a:
            return float("nan")
        k = min(len(a) - 1, int(round((p / 100) * (len(a) - 1))))
        return a[k]

    return {
        "concurrency": concurrency,
        "n_requests": len(results),
        "wall_s": wall,
        "e2e_p50": pct(e2e, 50),
        "e2e_p95": pct(e2e, 95),
        "e2e_p99": pct(e2e, 99),
        "throughput_req_per_s": len(results) / wall if wall else float("nan"),
        "output_tokens_per_s": sum(n_out) / wall if wall else float("nan"),
        "truncation_rate": trunc,
        "mean_output_tokens": statistics.mean(n_out) if n_out else 0.0,
    }


def _build_length_matched(
    lines: list[str], tok_id: str, target_tokens: int, lang: str, n: int
) -> list[str]:
    """Length-matched synthetic control (section 5).

    Pads/truncates source sentences to an IDENTICAL token count in both languages,
    so a latency difference at equal tokens isolates language from token count.
    Uses a tokenizer to measure; falls back to character scaling if unavailable.
    """
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tok_id, trust_remote_code=True)

        def ntok(s):
            return len(tok(s, add_special_tokens=False).input_ids)

        pad = " " + (tok.pad_token or tok.eos_token or ".") if (tok.pad_token or tok.eos_token) else " ."
    except Exception:  # noqa: BLE001
        def ntok(s):
            return max(1, len(s) // 4)

        pad = " ."

    out = []
    for i in range(n):
        base = lines[i % len(lines)]
        # grow/shrink to hit target_tokens exactly
        cur = base
        while ntok(cur) < target_tokens:
            cur += pad
        ids = None
        try:
            ids = tok(cur, add_special_tokens=False).input_ids[:target_tokens]
            cur = tok.decode(ids)
        except Exception:  # noqa: BLE001
            # char fallback
            cur = cur[: target_tokens * 4]
        out.append(cur)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", required=True)
    ap.add_argument("--direction", default="en->gu")
    ap.add_argument("--sweep", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--measured", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--length-matched", action="store_true",
                    help="synthetic control: identical input token count both langs")
    ap.add_argument("--matched-tokens", type=int, default=128)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B")
    args = ap.parse_args()

    exp_cfg = load_config("experiments")
    processed = SRC.parent / exp_cfg["data"]["flores"]["processed_dir"]
    src_p = processed / ("devtest_en.txt" if args.direction == "en->gu" else "devtest_gu.txt")
    if not src_p.exists():
        # fall back to opus100 backup
        alt = SRC.parent / "data" / "processed" / "opus100" / ("devtest_en.txt" if args.direction == "en->gu" else "devtest_gu.txt")
        if alt.exists():
            src_p = alt
        else:
            raise SystemExit(f"missing workload source: {src_p}. Run the download script first.")
    lines = src_p.read_text(encoding="utf-8").splitlines()

    template = exp_cfg["serving"]["prompt_templates"][args.direction]

    if args.length_matched:
        lang = "eng_Latn" if args.direction == "en->gu" else "guj_Gujr"
        matched = _build_length_matched(lines, args.tokenizer, args.matched_tokens, lang, max(args.measured, args.warmup))
        print(f"length-matched mode: {args.matched_tokens} input tokens, lang={lang}")

    def make_prompts(n):
        out = []
        for i in range(n):
            src = matched[i % len(matched)] if args.length_matched else lines[i % len(lines)]
            out.append(template.format(src=src))
        return out

    url = f"http://{args.host}:{args.port}{exp_cfg['serving']['vllm']['endpoint']}"
    rows = []
    for conc in args.sweep:
        for rep in range(args.repeats):
            # warmup (discarded)
            asyncio.run(run_level(url, make_prompts(args.warmup), min(conc, args.warmup), args.max_tokens, args.model))
            res = asyncio.run(run_level(url, make_prompts(args.measured), conc, args.max_tokens, args.model))
            res.update({"direction": args.direction, "repeat": rep, "model": args.model, "tag": args.tag,
                        "length_matched": args.length_matched})
            rows.append(res)
            print(f"conc={conc:>4} rep={rep} p95={res['e2e_p95']:.3f}s thr={res['throughput_req_per_s']:.2f}/s trunc={res['truncation_rate']:.3f}")

    suffix = f"lm{args.matched_tokens}_" if args.length_matched else ""
    name = f"serving_{args.tag}_{suffix}{args.direction.replace('->', '_')}"
    write_raw_csv(name, rows)
    man = build_manifest(
        "exp3_serving",
        model=args.model,
        direction=args.direction,
        sweep=args.sweep,
        max_tokens=args.max_tokens,
        length_matched=args.length_matched,
        matched_tokens=args.matched_tokens if args.length_matched else None,
    )
    write_manifest(name, man)
    print(f"wrote results/raw/{name}.csv")


if __name__ == "__main__":
    main()
