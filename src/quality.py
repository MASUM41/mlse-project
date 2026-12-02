"""Experiment 4: quality metrics (section 6).

One model load per (model, quant) cell computes every metric, and every metric
keeps per-item scores so stats.py can bootstrap the gu-vs-en gap (H4/H5).

Metric A  BPB      teacher-forced bits per UTF-8 byte (never per token across
                   languages). A BOS/EOS id is prepended so the first text token
                   is scored too (Qwen has no BOS; without this the first token
                   of every sentence silently drops out of the sum).
Metric B  chrF++   en<->gu translation, 3-shot from FLORES dev, greedy, stop at
                   newline. Per-item max_tokens = 1.5x reference tokens + 16 so
                   Gujarati (≈7x tokens on Qwen) is never truncated by a global cap.
                   Wrong-script outputs are counted (chrF alone misses them).
Metric C  Belebele passage + question + 4 lettered options, then "Answer:".
                   Prediction = argmax over the next-token log-prob of the four
                   letters. One forward per item (not four).

Backends
  vllm  primary. Same kernels as serving, loads llmcompressor checkpoints
        (FP8 / W8A16 / W4A16) directly. WSL2 only.
  hf    fallback for BF16 and for CPU/Windows testing. Batched by token budget;
        log-probs are computed from hidden states in chunks so the full
        [batch, seq, vocab] logits tensor is never materialised.

Usage
  python src/quality.py --model Qwen/Qwen2.5-1.5B --quant bf16 --out quality_qwen2.5-1.5b_bf16
  python src/quality.py --model models/qwen2.5-7b-int4 --quant int4 --backend vllm --out ...
  python src/quality.py --model gpt2 --backend hf --limit 8 --out smoke_gpt2   # pipeline check
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import (  # noqa: E402
    RAW_DIR,
    build_manifest,
    current_machine,
    load_config,
    set_seed,
    write_manifest,
    write_raw_json,
)

ROOT = SRC.parent
LN2 = math.log(2)
LETTERS = ("A", "B", "C", "D")
LANGS = ("eng_Latn", "guj_Gujr")
SHORT = {"eng_Latn": "en", "guj_Gujr": "gu"}
TOPK = 20  # vLLM default max_logprobs


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _lines(p: Path) -> list[str] | None:
    if not p.exists():
        return None
    out = [x.rstrip("\n") for x in p.read_text(encoding="utf-8").splitlines()]
    return [x for x in out if x.strip()] or None


def load_flores(split: str) -> dict[str, list[str]] | None:
    """data/processed/flores/{split}_{en,gu}.txt -> {lang: lines}, aligned."""
    d = ROOT / "data" / "processed" / "flores"
    en, gu = _lines(d / f"{split}_en.txt"), _lines(d / f"{split}_gu.txt")
    if not en or not gu or len(en) != len(gu):
        return None
    return {"eng_Latn": en, "guj_Gujr": gu}


def load_bpb_texts() -> tuple[dict[str, list[str]] | None, str]:
    """FLORES devtest sentences; fall back to Belebele's FLORES passages."""
    fl = load_flores("devtest")
    if fl:
        return fl, "flores_devtest"
    d = ROOT / "data" / "processed" / "belebele_flores"
    en, gu = _lines(d / "devtest_en.txt"), _lines(d / "devtest_gu.txt")
    if en and gu and len(en) == len(gu):
        return {"eng_Latn": en, "guj_Gujr": gu}, "belebele_flores_passages"
    return None, "missing"


def load_belebele(lang: str) -> list[dict] | None:
    """Parsed items {passage, question, choices[4], answer_idx}."""
    from belebele import parse_row

    for p in (ROOT / "data" / "processed" / f"belebele_{lang}.jsonl",
              ROOT / "data" / "raw" / "belebele" / f"{lang}.jsonl"):
        if not p.exists():
            continue
        items = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            items.append(r if "choices" in r else parse_row(r))
        return items
    return None


# ---------------------------------------------------------------------------
# Prompts (pure functions, unit-tested)
# ---------------------------------------------------------------------------
def belebele_prompt(item: dict) -> str:
    """Same English scaffold for both languages; only the content changes."""
    lines = [item["passage"].strip(), "", f"Question: {item['question'].strip()}"]
    for letter, c in zip(LETTERS, item["choices"]):
        lines.append(f"{letter}. {str(c).strip()}")
    lines.append("Answer:")
    return "\n".join(lines)


def build_prompt(template: str, src: str, shots: list[tuple[str, str]] | None = None) -> str:
    prefix = ""
    for s, t in shots or []:
        prefix += template.format(src=s) + " " + t + "\n\n"
    return prefix + template.format(src=src)


def letter_token_ids(tok) -> dict[int, list[int]]:
    """Map choice index -> candidate first-token ids for ' A' and 'A' variants."""
    out: dict[int, list[int]] = {}
    for i, L in enumerate(LETTERS):
        ids = set()
        for s in (" " + L, L):
            enc = tok(s, add_special_tokens=False).input_ids
            if enc:
                ids.add(enc[0])
        out[i] = sorted(ids)
    return out


def pick_letter(topk: dict[int, float], letter_ids: dict[int, list[int]]) -> int:
    """argmax over letters among the returned top-k log-probs; -1 if none present.

    Exact: a letter missing from the top-k has lower log-prob than every entry
    in it, so it can never beat a letter that is present.
    """
    best, best_lp = -1, -math.inf
    for i, ids in letter_ids.items():
        lp = max((topk[t] for t in ids if t in topk), default=-math.inf)
        if lp > best_lp:
            best, best_lp = i, lp
    return best


def max_tokens_for(ref_tokens: int, mult: float = 1.5, pad: int = 16) -> int:
    return int(math.ceil(ref_tokens * mult)) + pad


def clean_hyp(text: str) -> str:
    return text.split("\n", 1)[0].strip()


def is_gujarati(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(1 for c in letters if 0x0A80 <= ord(c) <= 0x0AFF) / len(letters) > 0.5


def is_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(1 for c in letters if "a" <= c.lower() <= "z") / len(letters) > 0.5


def flag_wrong_script(hyps: list[str], target_lang: str) -> dict:
    ok = is_gujarati if target_lang == "guj_Gujr" else is_latin
    bad = sum(1 for h in hyps if not ok(h))
    return {"wrong_script": bad, "total": len(hyps), "rate": bad / max(len(hyps), 1)}


def chrf_score(hyps: list[str], refs: list[str], word_order: int = 2) -> float:
    import sacrebleu

    return sacrebleu.corpus_chrf(hyps, [refs], word_order=word_order).score


def sentence_chrf(hyps: list[str], refs: list[str], word_order: int = 2) -> list[float]:
    from sacrebleu.metrics import CHRF

    m = CHRF(word_order=word_order)
    return [m.sentence_score(h, [r]).score for h, r in zip(hyps, refs)]


# ---------------------------------------------------------------------------
# Backends: identical interface
#   token_logprobs(seqs)            -> per seq, log p(t_i | t_<i) for i >= 1
#   next_token_topk(prompt_ids, k)  -> per prompt, {token_id: logprob}
#   generate(prompt_ids, max_toks)  -> per prompt, (text, n_tokens, truncated)
# ---------------------------------------------------------------------------
class VLLMBackend:
    name = "vllm"

    def __init__(self, model: str, tokenizer: str | None, max_model_len: int, gpu_mem: float, seed: int):
        from vllm import LLM

        self.llm = LLM(
            model=model,
            tokenizer=tokenizer or model,
            dtype="auto",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_mem,
            seed=seed,
            enable_prefix_caching=False,
            max_logprobs=TOPK,
        )
        self.tok = self.llm.get_tokenizer()
        self.max_model_len = max_model_len

    @staticmethod
    def _prompts(seqs):
        from vllm.inputs import TokensPrompt

        return [TokensPrompt(prompt_token_ids=list(s)) for s in seqs]

    def token_logprobs(self, seqs: list[list[int]]) -> list[list[float]]:
        from vllm import SamplingParams

        sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)
        outs = self.llm.generate(self._prompts(seqs), sp, use_tqdm=False)
        res = []
        for s, o in zip(seqs, outs):
            plp = o.prompt_logprobs  # [None, {id: Logprob}, ...]
            res.append([plp[i][s[i]].logprob for i in range(1, len(s))])
        return res

    def next_token_topk(self, seqs: list[list[int]], k: int = TOPK) -> list[dict[int, float]]:
        from vllm import SamplingParams

        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=k)
        outs = self.llm.generate(self._prompts(seqs), sp, use_tqdm=False)
        return [{tid: lp.logprob for tid, lp in o.outputs[0].logprobs[0].items()} for o in outs]

    def generate(self, seqs: list[list[int]], max_toks: list[int], seed: int = 0) -> list[tuple[str, int, bool]]:
        from vllm import SamplingParams

        sps = [SamplingParams(max_tokens=m, temperature=0.0, stop=["\n"], seed=seed) for m in max_toks]
        outs = self.llm.generate(self._prompts(seqs), sps, use_tqdm=False)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason == "length")
                for o in outs]


class HFBackend:
    name = "hf"

    def __init__(self, model: str, tokenizer: str | None, max_model_len: int, token_budget: int = 8192, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(tokenizer or model, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=dtype, trust_remote_code=True
        ).to(self.device).eval()
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        self.token_budget = token_budget
        self.lm_head = self.model.get_output_embeddings()
        # Clamp to the model's REAL context window, not the CLI value. Gujarati
        # tokenizes ~7x English, so passages can silently exceed the true limit
        # (e.g. gpt2=1024 vs --max-model-len 4096) and trigger a CUDA index
        # assert. Capping here makes overflow a counted skip, not a crash.
        cfg = getattr(self.model, "config", None)
        real = getattr(cfg, "max_position_embeddings", None) or max_model_len
        self.max_model_len = min(int(max_model_len), int(real))
        if self.max_model_len < int(max_model_len):
            print(f"  [hf] clamped max_model_len {max_model_len} -> {self.max_model_len} (model limit)")

    def _batches(self, seqs):
        """Length-sorted batches under a padded-token budget. Yields index lists."""
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        batch: list[int] = []
        for i in order:
            longest = max([len(seqs[j]) for j in batch] + [len(seqs[i])])
            if batch and longest * (len(batch) + 1) > self.token_budget:
                yield batch
                batch = []
            batch.append(i)
        if batch:
            yield batch

    def _hidden(self, seqs, idx):
        """Right-padded forward through the decoder; returns (hidden, lengths)."""
        torch = self.torch
        L = max(len(seqs[i]) for i in idx)
        ids = torch.full((len(idx), L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, : len(seqs[i])] = torch.tensor(seqs[i])
            mask[r, : len(seqs[i])] = 1
        out = self.model.base_model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device))
        return out.last_hidden_state, [len(seqs[i]) for i in idx]

    def token_logprobs(self, seqs: list[list[int]]) -> list[list[float]]:
        torch = self.torch
        res: list[list[float]] = [None] * len(seqs)  # type: ignore[list-item]
        with torch.inference_mode():
            for idx in self._batches(seqs):
                h, lens = self._hidden(seqs, idx)
                for r, i in enumerate(idx):
                    n = lens[r]
                    tgt = torch.tensor(seqs[i][1:n], device=self.device)
                    vals = []
                    for a in range(0, n - 1, 1024):  # chunked vocab projection
                        logits = self.lm_head(h[r, a : min(a + 1024, n - 1)]).float()
                        lp = logits.log_softmax(-1)
                        vals.append(lp.gather(1, tgt[a : a + lp.shape[0]].unsqueeze(1)).squeeze(1))
                    res[i] = torch.cat(vals).tolist() if vals else []
        return res

    def next_token_topk(self, seqs: list[list[int]], k: int = TOPK) -> list[dict[int, float]]:
        torch = self.torch
        res: list[dict[int, float]] = [None] * len(seqs)  # type: ignore[list-item]
        with torch.inference_mode():
            for idx in self._batches(seqs):
                h, lens = self._hidden(seqs, idx)
                last = torch.stack([h[r, lens[r] - 1] for r in range(len(idx))])
                lp = self.lm_head(last).float().log_softmax(-1)
                top = lp.topk(k, dim=-1)
                for r, i in enumerate(idx):
                    res[i] = dict(zip(top.indices[r].tolist(), top.values[r].tolist()))
        return res

    def generate(self, seqs: list[list[int]], max_toks: list[int], seed: int = 0, batch_size: int = 16):
        torch = self.torch
        res: list[tuple[str, int, bool]] = [None] * len(seqs)  # type: ignore[list-item]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        with torch.inference_mode():
            for b in range(0, len(order), batch_size):
                idx = order[b : b + batch_size]
                L = max(len(seqs[i]) for i in idx)
                ids = torch.full((len(idx), L), self.pad_id, dtype=torch.long)
                mask = torch.zeros((len(idx), L), dtype=torch.long)
                for r, i in enumerate(idx):  # left padding for generation
                    ids[r, L - len(seqs[i]):] = torch.tensor(seqs[i])
                    mask[r, L - len(seqs[i]):] = 1
                cap = max(max_toks[i] for i in idx)
                gen = self.model.generate(
                    input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                    max_new_tokens=cap, do_sample=False, pad_token_id=self.pad_id,
                    stop_strings=["\n"], tokenizer=self.tok,
                )[:, L:]
                eos = self.tok.eos_token_id
                for r, i in enumerate(idx):
                    toks = gen[r].tolist()[: max_toks[i]]  # enforce per-item cap
                    ended = False
                    for stop_id in (eos, self.pad_id):  # finished rows are padded
                        if stop_id is not None and stop_id in toks:
                            toks, ended = toks[: toks.index(stop_id)], True
                    text = self.tok.decode(toks, skip_special_tokens=True)
                    stopped = ended or "\n" in text
                    n = len(self.tok(text.split("\n", 1)[0], add_special_tokens=False).input_ids)
                    res[i] = (text, n, not stopped)
        return res


def make_backend(name: str, model: str, tokenizer: str | None, max_model_len: int, gpu_mem: float, seed: int):
    if name == "auto":
        try:
            import vllm  # noqa: F401

            name = "vllm"
        except Exception:  # noqa: BLE001
            name = "hf"
    if name == "vllm":
        return VLLMBackend(model, tokenizer, max_model_len, gpu_mem, seed)
    return HFBackend(model, tokenizer, max_model_len)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _start_id(tok) -> int:
    for t in (tok.bos_token_id, tok.eos_token_id):
        if t is not None:
            return t
    raise ValueError("tokenizer has neither BOS nor EOS; cannot score the first token")


def run_bpb(be, texts: dict[str, list[str]], limit: int | None) -> dict:
    tok = be.tok
    start = _start_id(tok)
    out = {}
    for lang, lines in texts.items():
        lines = lines[:limit] if limit else lines
        seqs, keep = [], []
        for t in lines:
            ids = [start] + tok(t, add_special_tokens=False).input_ids
            if len(ids) <= be.max_model_len:
                seqs.append(ids)
                keep.append(t)
        lps = be.token_logprobs(seqs)
        bits = [-sum(lp) / LN2 for lp in lps]
        nbytes = [len(t.encode("utf-8")) for t in keep]
        out[lang] = {
            "bpb": sum(bits) / sum(nbytes),
            "n": len(keep),
            "skipped_too_long": len(lines) - len(keep),
            "skip_rate": (len(lines) - len(keep)) / max(len(lines), 1),
            "tokens_per_byte": sum(len(s) - 1 for s in seqs) / sum(nbytes),
            "item_bits": bits,
            "item_bytes": nbytes,
        }
        print(f"  bpb[{SHORT[lang]}] = {out[lang]['bpb']:.4f}  (n={len(keep)}, "
              f"skip={out[lang]['skip_rate']:.3f})")
    return out


def run_belebele(be, limit: int | None) -> dict:
    tok = be.tok
    lid = letter_token_ids(tok)
    out = {}
    for lang in LANGS:
        items = load_belebele(lang)
        if not items:
            print(f"  belebele[{SHORT[lang]}]: no data, skipped")
            continue
        items = items[:limit] if limit else items
        seqs, keep = [], []
        for k, it in enumerate(items):
            ids = tok(belebele_prompt(it), add_special_tokens=False).input_ids
            if tok.bos_token_id is not None:
                ids = [tok.bos_token_id] + ids
            if len(ids) < be.max_model_len:
                seqs.append(ids)
                keep.append(k)
        topk = be.next_token_topk(seqs)
        preds = [pick_letter(t, lid) for t in topk]
        correct = [int(p == items[k]["answer_idx"]) for p, k in zip(preds, keep)]
        out[lang] = {
            "accuracy": sum(correct) / max(len(correct), 1),
            "n": len(correct),
            "skipped_too_long": len(items) - len(keep),
            "no_letter_in_topk": sum(1 for p in preds if p < 0),
            "pred_distribution": {L: preds.count(i) for i, L in enumerate(LETTERS)},
            "mean_prompt_tokens": sum(map(len, seqs)) / max(len(seqs), 1),
            "item_correct": correct,
            "item_index": keep,
        }
        print(f"  belebele[{SHORT[lang]}] = {out[lang]['accuracy']:.4f}  (n={len(correct)}, "
              f"no_letter={out[lang]['no_letter_in_topk']}, dist={out[lang]['pred_distribution']})")
    return out


def run_chrf(be, exp_cfg: dict, limit: int | None, seed: int) -> dict:
    test, dev = load_flores("devtest"), load_flores("dev")
    if not test or not dev:
        print("  chrF: FLORES devtest/dev missing (gated) -> skipped")
        return {"skipped": "flores_missing"}
    tok = be.tok
    qcfg = exp_cfg["quality"]["chrf"]
    templates = exp_cfg["serving"]["prompt_templates"]
    n_shots = qcfg.get("shots", 3)
    out = {}
    for direction in qcfg["directions"]:
        s_lang, t_lang = ("eng_Latn", "guj_Gujr") if direction == "en->gu" else ("guj_Gujr", "eng_Latn")
        shots = list(zip(dev[s_lang][:n_shots], dev[t_lang][:n_shots]))
        srcs = test[s_lang][:limit] if limit else test[s_lang]
        refs = test[t_lang][: len(srcs)]
        seqs = [tok(build_prompt(templates[direction], s, shots), add_special_tokens=False).input_ids for s in srcs]
        if tok.bos_token_id is not None:
            seqs = [[tok.bos_token_id] + s for s in seqs]
        caps = [max_tokens_for(len(tok(r, add_special_tokens=False).input_ids)) for r in refs]
        caps = [min(c, be.max_model_len - len(s) - 1) for c, s in zip(caps, seqs)]
        gens = be.generate(seqs, caps, seed=seed)
        hyps = [clean_hyp(g[0]) for g in gens]
        ws = flag_wrong_script(hyps, t_lang)
        out[direction] = {
            "chrf": chrf_score(hyps, refs, qcfg.get("word_order", 2)),
            "n": len(hyps),
            "truncation_rate": sum(g[2] for g in gens) / max(len(gens), 1),
            "mean_output_tokens": sum(g[1] for g in gens) / max(len(gens), 1),
            "wrong_script": ws,
            "item_chrf": sentence_chrf(hyps, refs, qcfg.get("word_order", 2)),
            "hyps": hyps,
        }
        print(f"  chrF++[{direction}] = {out[direction]['chrf']:.2f}  trunc={out[direction]['truncation_rate']:.3f} "
              f"wrong_script={ws['rate']:.3f}")
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="hf id or local checkpoint dir")
    ap.add_argument("--tokenizer", default=None, help="defaults to --model")
    ap.add_argument("--quant", default="bf16", help="label only: bf16|fp8|int8|int4")
    ap.add_argument("--size", default=None, help="label, e.g. qwen2.5-7b (for tables)")
    ap.add_argument("--calib", default=None, help="label for calibration set (H5)")
    ap.add_argument("--metrics", nargs="+", default=["bpb", "belebele", "chrf"])
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=None, help="first N items per set (smoke runs)")
    ap.add_argument("--out", required=True, help="results/raw/<out>.json")
    ap.add_argument("--force", action="store_true", help="recompute even if output exists")
    ap.add_argument("--merge", action="store_true",
                    help="keep existing keys and only add/replace the requested metrics")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    out_path = RAW_DIR / f"{args.out}.json"
    merge_existing = None
    if out_path.exists():
        if args.merge:
            import json as _json

            merge_existing = _json.loads(out_path.read_text(encoding="utf-8"))
        elif not args.force:
            print(f"[skip] {out_path} exists (use --force or --merge)")
            return

    exp_cfg = load_config("experiments")
    seed = exp_cfg.get("seed", 0)
    set_seed(seed)

    t0 = time.perf_counter()
    be = make_backend(args.backend, args.model, args.tokenizer, args.max_model_len, args.gpu_mem, seed)
    load_s = time.perf_counter() - t0
    print(f"[{be.name}] loaded {args.model} in {load_s:.1f}s")

    result: dict = {
        "model": args.model, "quant": args.quant, "size": args.size, "calib": args.calib,
        "backend": be.name, "machine": current_machine(), "limit": args.limit,
        "timings_s": {"load": load_s},
    }
    if merge_existing:
        # start from the existing record so unspecified metrics are preserved
        result = merge_existing
        result.setdefault("timings_s", {})["load"] = load_s
        result["backend"] = be.name
    if "bpb" in args.metrics:
        texts, src = load_bpb_texts()
        if texts:
            t = time.perf_counter()
            result["bpb"] = run_bpb(be, texts, args.limit)
            result["bpb_source"] = src
            result["timings_s"]["bpb"] = time.perf_counter() - t
    if "belebele" in args.metrics:
        t = time.perf_counter()
        result["belebele"] = run_belebele(be, args.limit)
        result["timings_s"]["belebele"] = time.perf_counter() - t
    if "chrf" in args.metrics:
        t = time.perf_counter()
        result["chrf"] = run_chrf(be, exp_cfg, args.limit, seed)
        result["timings_s"]["chrf"] = time.perf_counter() - t

    man = build_manifest("exp4_quality", model=args.model, quant=args.quant, backend=be.name,
                         metrics=args.metrics, limit=args.limit, out=args.out)
    result["manifest"] = man
    write_raw_json(args.out, result)
    write_manifest(args.out, man)
    print(f"wrote {out_path}  ({time.perf_counter() - t0:.1f}s total)")


if __name__ == "__main__":
    main()
