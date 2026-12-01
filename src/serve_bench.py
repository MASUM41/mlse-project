"""Experiment 3: serving benchmark against a running vLLM server (section 5).

Closed-loop concurrency sweep on /v1/completions with STREAMING, so TTFT and
TPOT are real measurements (non-streaming responses only give end-to-end).

Workloads
  natural          FLORES (or Belebele-passage) sentences, en->gu and gu->en,
                   greedy, stop at newline. Output length is whatever the model
                   produces -> the realistic Gujarati cost.
  length-matched   control: the prompt is sent as exactly N token ids and the
                   model is forced to emit exactly M tokens (ignore_eos, no stop).
                   Same token counts in both languages, so any remaining latency
                   gap is language, not token count.

Per level it records p50/p95/p99 of TTFT, TPOT and e2e, throughput, truncation
rate, and vLLM preemptions (from /metrics) -> the knee in thresholds.yaml.

Usage (WSL2, server started by scripts/03_serving.sh):
  python src/serve_bench.py --model Qwen/Qwen2.5-7B --direction en->gu --tag qwen7b_bf16
  python src/serve_bench.py --model Qwen/Qwen2.5-7B --direction gu->en --tag qwen7b_bf16 \
      --length-matched --matched-tokens 128 --matched-output 64
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import build_manifest, load_config, write_manifest, write_raw_csv  # noqa: E402

ROOT = SRC.parent


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------
def pct(values: list[float], p: float) -> float:
    """Nearest-rank percentile; NaN on empty."""
    a = sorted(v for v in values if v is not None and not math.isnan(v))
    if not a:
        return float("nan")
    k = min(len(a) - 1, max(0, int(math.ceil(p / 100 * len(a))) - 1))
    return a[k]


def parse_sse_line(line: str) -> dict | None:
    """One 'data: {...}' line -> dict; None for keep-alives and [DONE]."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    body = line[5:].strip()
    if not body or body == "[DONE]":
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


_PREEMPT_RE = re.compile(r"^vllm:num_preemptions(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M)


def parse_preemptions(metrics_text: str) -> float:
    return sum(float(m) for m in _PREEMPT_RE.findall(metrics_text))


def summarize(results: list[dict], wall: float, concurrency: int, preempt: float) -> dict:
    ok = [r for r in results if r.get("error") is None]
    n_out = [r["n_output_tokens"] for r in ok]

    def col(k):
        return [r[k] for r in ok]

    row = {
        "concurrency": concurrency,
        "n_requests": len(results),
        "n_errors": len(results) - len(ok),
        "wall_s": wall,
        "throughput_req_per_s": len(ok) / wall if wall else float("nan"),
        "output_tokens_per_s": sum(n_out) / wall if wall else float("nan"),
        "mean_prompt_tokens": sum(col("n_prompt_tokens")) / max(len(ok), 1),
        "mean_output_tokens": sum(n_out) / max(len(ok), 1),
        "truncation_rate": sum(col("truncated")) / max(len(ok), 1),
        "preemptions": preempt,
    }
    for k in ("ttft", "tpot", "e2e"):
        for p in (50, 95, 99):
            row[f"{k}_p{p}"] = pct(col(k), p)
        row[f"{k}_mean"] = sum(col(k)) / max(len(ok), 1)
    return row


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
async def one_request(session, url: str, payload: dict) -> dict:
    t0 = time.perf_counter()
    ttft = None
    text_parts: list[str] = []
    finish = None
    usage: dict = {}
    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                return {"error": f"HTTP {resp.status}: {(await resp.text())[:200]}"}
            async for raw in resp.content:
                ev = parse_sse_line(raw.decode("utf-8", errors="ignore"))
                if ev is None:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    if ch.get("text"):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        text_parts.append(ch["text"])
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    e2e = time.perf_counter() - t0
    n_out = usage.get("completion_tokens") or 0
    ttft = ttft if ttft is not None else e2e
    return {
        "error": None,
        "e2e": e2e,
        "ttft": ttft,
        "tpot": (e2e - ttft) / (n_out - 1) if n_out > 1 else float("nan"),
        "n_output_tokens": n_out,
        "n_prompt_tokens": usage.get("prompt_tokens") or 0,
        "truncated": int(finish == "length"),
    }


async def fetch_preemptions(session, base: str) -> float:
    try:
        async with session.get(f"{base}/metrics") as r:
            return parse_preemptions(await r.text())
    except Exception:  # noqa: BLE001
        return float("nan")


async def run_level(base: str, endpoint: str, payloads: list[dict], concurrency: int) -> dict:
    import aiohttp

    sem = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    conn = aiohttp.TCPConnector(limit=concurrency)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        p0 = await fetch_preemptions(session, base)

        async def worker(p):
            async with sem:
                return await one_request(session, base + endpoint, p)

        t0 = time.perf_counter()
        results = await asyncio.gather(*[worker(p) for p in payloads])
        wall = time.perf_counter() - t0
        p1 = await fetch_preemptions(session, base)
    row = summarize(results, wall, concurrency, p1 - p0)
    errs = [r["error"] for r in results if r.get("error")]
    if errs:
        print(f"    {len(errs)} errors, first: {errs[0]}")
    return row


# ---------------------------------------------------------------------------
# Workloads
# ---------------------------------------------------------------------------
def load_sources(direction: str, prefer: str | None = None) -> tuple[list[str], str]:
    src_lang = "en" if direction == "en->gu" else "gu"
    order = ("flores", "belebele_flores", "opus100")
    if prefer:
        order = (prefer,) + tuple(d for d in order if d != prefer)
    for d in order:
        p = ROOT / "data" / "processed" / d / f"devtest_{src_lang}.txt"
        if p.exists():
            lines = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
            if lines:
                return lines, d
    raise SystemExit(f"no source text for {direction}; run scripts/02_download_data.sh")


SYS_TRANSLATE = ("You are a professional translator. Translate the user's sentence. "
                 "Output only the translation, with no notes or explanations.")


def natural_payloads(model, lines, template, n, max_tokens, stop_token_ids=None,
                     tok=None, use_chat_template: bool = True,
                     repetition_penalty: float = 1.1) -> list[dict]:
    """Completion payloads. For instruct models, wrap the prompt in the chat
    template (with a translator system prompt) so the model performs the task and
    terminates; a raw prompt makes instruct models ramble -> ~100% truncation.
    A small repetition penalty breaks the greedy loops tiny models fall into."""
    apply_tmpl = None
    if use_chat_template and tok is not None and getattr(tok, "chat_template", None):
        def apply_tmpl(s):
            return tok.apply_chat_template(
                [{"role": "system", "content": SYS_TRANSLATE},
                 {"role": "user", "content": s}],
                tokenize=False, add_generation_prompt=True,
            )
    out = []
    for i in range(n):
        raw = template.format(src=lines[i % len(lines)])
        prompt = apply_tmpl(raw) if apply_tmpl else raw
        p = {
            "model": model, "prompt": prompt,
            "max_tokens": max_tokens, "temperature": 0.0, "stop": ["\n"],
            "repetition_penalty": repetition_penalty,
            "stream": True, "stream_options": {"include_usage": True},
        }
        if stop_token_ids:
            p["stop_token_ids"] = stop_token_ids
        out.append(p)
    return out




def _eos_ids(model_ref: str, tok_ref: str | None) -> list[int]:
    """Model EOS/stop ids so generation terminates even without a newline."""
    try:
        from transformers import AutoTokenizer

        t = AutoTokenizer.from_pretrained(tok_ref or model_ref, trust_remote_code=True)
        ids = set()
        for attr in ("eos_token_id", "eot_id", "im_end_id"):
            v = getattr(t, attr, None)
            if isinstance(v, int):
                ids.add(v)
        # chat-template end tokens
        for name in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>", "<|end|>"):
            try:
                tid = t.convert_tokens_to_ids(name)
                if isinstance(tid, int) and tid >= 0:
                    ids.add(tid)
            except Exception:  # noqa: BLE001
                pass
        return sorted(ids)
    except Exception:  # noqa: BLE001
        return []



def matched_payloads(model, lines, tok, n_in, n_out, n) -> list[dict]:
    """Exactly n_in prompt token ids and exactly n_out generated tokens."""
    ids_pool: list[int] = []
    out = []
    i = 0
    while len(out) < n:
        while len(ids_pool) < n_in:
            ids_pool += tok(lines[i % len(lines)] + "\n", add_special_tokens=False).input_ids
            i += 1
        out.append({
            "model": model, "prompt": ids_pool[:n_in], "max_tokens": n_out, "min_tokens": n_out,
            "ignore_eos": True, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True},
        })
        ids_pool = ids_pool[n_in:]
    return out


def main() -> None:
    exp_cfg = load_config("experiments")
    thr = load_config("thresholds")["latency"]
    vcfg = exp_cfg["serving"]["vllm"]

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=vcfg["host"])
    ap.add_argument("--port", type=int, default=vcfg["port"])
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--tokenizer", default=None, help="for --length-matched (default --model)")
    ap.add_argument("--input-source", default=None, choices=[None, "flores", "belebele_flores", "opus100"],
                    help="prefer this corpus for prompts (smoke uses short opus100)")
    ap.add_argument("--direction", default="en->gu", choices=["en->gu", "gu->en"])
    ap.add_argument("--sweep", type=int, nargs="+", default=thr["concurrency_sweep"])
    ap.add_argument("--warmup", type=int, default=thr["warmup_requests"])
    ap.add_argument("--measured", type=int, default=thr["measured_requests"])
    ap.add_argument("--repeats", type=int, default=thr["repeats"])
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="natural-mode cap (default: 768 for ->gu, 256 for ->en)")
    ap.add_argument("--length-matched", action="store_true")
    ap.add_argument("--matched-tokens", type=int, default=exp_cfg["serving"]["length_matched_max_tokens"])
    ap.add_argument("--matched-output", type=int, default=64)
    ap.add_argument("--stop-on-knee", action="store_true",
                    help="stop sweeping once p95 e2e exceeds the threshold twice in a row")
    ap.add_argument("--gpu", default="rtx_4090")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    lines, source = load_sources(args.direction, prefer=args.input_source)
    base = f"http://{args.host}:{args.port}"
    endpoint = vcfg["endpoint"]
    n_total = args.warmup + args.measured

    if args.length_matched:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model, trust_remote_code=True)
        payloads = matched_payloads(args.model, lines, tok, args.matched_tokens, args.matched_output, n_total)
        print(f"length-matched: {args.matched_tokens} in / {args.matched_output} out tokens")
    else:
        cap = args.max_tokens or (768 if args.direction == "en->gu" else 256)
        template = exp_cfg["serving"]["prompt_templates"][args.direction]
        eos = _eos_ids(args.model, args.tokenizer)
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model, trust_remote_code=True)
        payloads = natural_payloads(args.model, lines, template, n_total, cap,
                                    stop_token_ids=eos, tok=tok)
        print(f"natural: max_tokens={cap}, stop_token_ids={eos}, "
              f"chat_template={getattr(tok, 'chat_template', None) is not None}")

    p95_max = thr["p95_e2e_seconds_max"].get(args.gpu, float("inf"))
    rows, over = [], 0
    for conc in args.sweep:
        warm = asyncio.run(run_level(base, endpoint, payloads[: args.warmup], min(conc, args.warmup)))
        del warm  # discarded; one warmup per level, not per repeat
        for rep in range(args.repeats):
            res = asyncio.run(run_level(base, endpoint, payloads[args.warmup:], conc))
            res.update({"direction": args.direction, "repeat": rep, "model": args.model, "tag": args.tag,
                        "length_matched": args.length_matched, "source": source, "gpu": args.gpu})
            rows.append(res)
            print(f"conc={conc:>4} rep={rep} ttft95={res['ttft_p95']:.3f}s tpot50={res['tpot_p50'] * 1e3:.1f}ms "
                  f"e2e95={res['e2e_p95']:.3f}s thr={res['throughput_req_per_s']:.2f}/s "
                  f"trunc={res['truncation_rate']:.3f} preempt={res['preemptions']:.0f}", flush=True)
        lvl = [r for r in rows if r["concurrency"] == conc]
        if sum(r["truncation_rate"] for r in lvl) / len(lvl) > thr["max_truncation_rate"] and not args.length_matched:
            print(f"  WARNING truncation above {thr['max_truncation_rate']:.0%}: this level is INVALID per thresholds")
        over = over + 1 if min(r["e2e_p95"] for r in lvl) > p95_max else 0
        if args.stop_on_knee and over >= 2:
            print(f"  knee passed (p95 > {p95_max}s twice); stopping sweep")
            break
        # incremental write so a crash/interrupt never loses completed levels
        _suffix = f"lm{args.matched_tokens}x{args.matched_output}_" if args.length_matched else ""
        _name = f"serving_{args.tag}_{_suffix}{args.direction.replace('->', '_')}"
        write_raw_csv(_name, rows)

    suffix = f"lm{args.matched_tokens}x{args.matched_output}_" if args.length_matched else ""
    name = f"serving_{args.tag}_{suffix}{args.direction.replace('->', '_')}"
    write_raw_csv(name, rows)
    write_manifest(name, build_manifest(
        "exp3_serving", model=args.model, direction=args.direction, sweep=args.sweep,
        length_matched=args.length_matched, matched_tokens=args.matched_tokens,
        matched_output=args.matched_output, source=source, gpu=args.gpu,
    ))
    print(f"wrote results/raw/{name}.csv")


if __name__ == "__main__":
    main()
