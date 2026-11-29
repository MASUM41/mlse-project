"""Experiment 1: tokenizer inflation (CPU only, section 3).

Per (tokenizer, sentence, language) compute token counts and inflation ratios
n_tok_gu / n_tok_en. Also tokens/word, /char, /byte, and the fraction of Gujarati
tokens that are byte-fallback pieces (byte-level BPE decoding to < 1 char).

Output: results/raw/tokenizers.csv (one row per tokenizer, sentence, language)
        results/tables/tokenizers_summary.csv (per-tokenizer aggregates)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import (  # noqa: E402
    build_manifest,
    load_config,
    load_yaml,
    set_seed,
    write_manifest,
    write_raw_csv,
    write_raw_json,
)


def load_parallel_texts(processed_dir: Path) -> list[tuple[str, str]]:
    """Load aligned (en, gu) pairs. Expects en.txt / gu.txt line-aligned."""
    en_p = processed_dir / "devtest_en.txt"
    gu_p = processed_dir / "devtest_gu.txt"
    if not (en_p.exists() and gu_p.exists()):
        raise FileNotFoundError(
            f"missing {en_p} / {gu_p}. Run scripts/02_download_data.sh first."
        )
    en = en_p.read_text(encoding="utf-8").splitlines()
    gu = gu_p.read_text(encoding="utf-8").splitlines()
    if len(en) != len(gu):
        raise ValueError(f"unaligned pairs: {len(en)} en vs {len(gu)} gu")
    return list(zip(en, gu))


def _token_stats(tok, text: str) -> dict:
    """Per-text token counts and normalizers (section 3 code block)."""
    ids = tok(text, add_special_tokens=False).input_ids
    n_tok = len(ids)
    n_char = len(text)
    n_byte = len(text.encode("utf-8"))
    n_word = len(text.split())
    return {
        "n_tok": n_tok,
        "n_char": n_char,
        "n_byte": n_byte,
        "n_word": n_word,
        "tok_per_word": n_tok / n_word if n_word else float("nan"),
        "tok_per_char": n_tok / n_char if n_char else float("nan"),
        "tok_per_byte": n_tok / n_byte if n_byte else float("nan"),
        "ids": ids,
    }


def _byte_fallback_fraction(tok, ids: list[int]) -> float:
    """Fraction of tokens that decode to less than one full character.

    For byte-level BPE this catches pieces that are partial-UTF-8 fragments.
    Approximation via decoding each id individually.
    """
    if not ids:
        return float("nan")
    frag = 0
    for i in ids:
        piece = tok.decode([i], skip_special_tokens=False)
        # Count as fragment if it is empty or decodes to a replacement char.
        if piece == "" or "\ufffd" in piece:
            frag += 1
    return frag / len(ids)


def roundtrip_ok(tok, text: str) -> bool:
    """Sanity 10.2: decode(encode(text)) == text."""
    ids = tok(text, add_special_tokens=False).input_ids
    return tok.decode(ids, skip_special_tokens=False) == text


def evaluate_tokenizer(tok_id: str, tok, pairs: list[tuple[str, str]], max_sentences: int | None) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    n_pairs = len(pairs) if max_sentences is None else min(max_sentences, len(pairs))
    rt_fail = 0
    ratios: list[float] = []
    gu_bf: list[float] = []
    for idx in range(n_pairs):
        en, gu = pairs[idx]
        if not roundtrip_ok(tok, gu):
            rt_fail += 1
        s_en = _token_stats(tok, en)
        s_gu = _token_stats(tok, gu)
        ratio = s_gu["n_tok"] / s_en["n_tok"] if s_en["n_tok"] else float("nan")
        ratios.append(ratio)
        bf = _byte_fallback_fraction(tok, s_gu["ids"])
        gu_bf.append(bf)
        rows.append(
            {
                "tokenizer": tok_id,
                "sent_idx": idx,
                "lang": "eng_Latn",
                **{k: v for k, v in s_en.items() if k != "ids"},
                "inflation_ratio": None,
                "byte_fallback_frac": None,
                "vocab_size": tok.vocab_size,
            }
        )
        rows.append(
            {
                "tokenizer": tok_id,
                "sent_idx": idx,
                "lang": "guj_Gujr",
                **{k: v for k, v in s_gu.items() if k != "ids"},
                "inflation_ratio": ratio,
                "byte_fallback_frac": bf,
                "vocab_size": tok.vocab_size,
            }
        )
    import numpy as np

    a = np.asarray(ratios, dtype=float)
    summary = {
        "tokenizer": tok_id,
        "vocab_size": tok.vocab_size,
        "n_sentences": n_pairs,
        "ratio_mean": float(np.nanmean(a)),
        "ratio_median": float(np.nanmedian(a)),
        "ratio_p5": float(np.nanpercentile(a, 5)),
        "ratio_p95": float(np.nanpercentile(a, 95)),
        "byte_fallback_mean": float(np.nanmean(gu_bf)),
        "roundtrip_failures": rt_fail,
    }
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sentences", type=int, default=None, help="debug subset")
    ap.add_argument("--config", default="experiments")
    ap.add_argument("--data-dir", default=None, help="override processed data dir")
    ap.add_argument("--tag", default="flores", help="corpus tag for output filenames")
    args = ap.parse_args()

    set_seed(0)
    exp_cfg = load_config(args.config)
    models_cfg = load_yaml(SRC.parent / "configs" / "models.yaml")

    from transformers import AutoTokenizer

    processed = (
        Path(args.data_dir) if args.data_dir
        else SRC.parent / exp_cfg["data"]["flores"]["processed_dir"]
    )
    pairs = load_parallel_texts(processed)
    print(f"loaded {len(pairs)} aligned en/gu pairs")

    all_rows: list[dict] = []
    summaries: list[dict] = []
    for entry in models_cfg["tokenizers"]:
        tid = entry["id"]
        hid = entry["hf_id"]
        try:
            tok = AutoTokenizer.from_pretrained(hid, trust_remote_code=True)
        except Exception as e:  # noqa: BLE001
            print(f"[SKIP] {tid} ({hid}): {type(e).__name__}: {e}", file=sys.stderr)
            continue
        rows, summ = evaluate_tokenizer(tid, tok, pairs, args.max_sentences)
        all_rows.extend(rows)
        summaries.append(summ)
        print(
            f"[OK] {tid:16s} vocab={summ['vocab_size']:>7} "
            f"ratio median={summ['ratio_median']:.2f} p95={summ['ratio_p95']:.2f} "
            f"bf={summ['byte_fallback_mean']:.2f}"
        )

    write_raw_csv(f"tokenizers_{args.tag}", all_rows)
    # summary table
    import pandas as pd

    tbl_dir = SRC.parent / "results" / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(tbl_dir / f"tokenizers_{args.tag}_summary.csv", index=False)

    man = build_manifest(
        "exp1_tokenizers",
        corpus=args.tag,
        n_pairs=len(pairs),
        tokenizers=[s["tokenizer"] for s in summaries],
        max_sentences=args.max_sentences,
    )
    write_manifest(f"exp1_tokenizers_{args.tag}", man)
    write_raw_json(f"exp1_summary_{args.tag}", summaries)
    print(f"wrote results/raw/tokenizers_{args.tag}.csv and results/tables/tokenizers_{args.tag}_summary.csv")


if __name__ == "__main__":
    main()
