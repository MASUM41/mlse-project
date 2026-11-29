"""Belebele parsing + scoring glue (section 6, Metric C).

Turns Belebele rows into the {question, choices:[4], answer_idx} format that
quality.belebele_loglik_accuracy expects, and provides prompt formatting.

Belebele schema (CHECK against your copy): fields typically include
  link, question_number, flores_passage, question, mc_answer1..mc_answer4,
  correct_answer_num (1..4), dialect, ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

ROOT = SRC.parent

ANSWER_FIELDS = ("mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4")


def parse_row(row: dict) -> dict:
    """Convert one Belebele row -> {question, choices, answer_idx, passage}."""
    passage = row.get("flores_passage", "")
    question = row.get("question", "")
    choices = [row.get(f) for f in ANSWER_FIELDS]
    if any(c is None for c in choices):
        raise KeyError(f"missing mc_answer fields; keys={list(row.keys())}")
    # correct_answer_num is 1-based
    ans = row.get("correct_answer_num")
    answer_idx = int(ans) - 1 if ans is not None else None
    return {
        "passage": passage,
        "question": question,
        "choices": choices,
        "answer_idx": answer_idx,
    }


def format_prompt(item: dict, with_choices: bool = True) -> str:
    """Context string used for log-likelihood scoring.

    The letter is appended by quality.belebele_loglik_accuracy as
    '<ctx>\\nAnswer: <LETTER>', so here we only build the stem.
    """
    lines = [item["passage"], "", item["question"]]
    if with_choices:
        for letter, c in zip("ABCD", item["choices"]):
            lines.append(f"{letter}. {c}")
    return "\n".join(lines)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def convert_file(in_path: Path, out_path: Path) -> int:
    rows = load_jsonl(in_path)
    items = []
    for r in rows:
        it = parse_row(r)
        it["prompt_ctx"] = format_prompt(it, with_choices=False)
        items.append(it)
    out_path.write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in items), encoding="utf-8"
    )
    return len(items)


def _selftest() -> None:
    """Validate parser on a synthetic row shaped like Belebele."""
    row = {
        "link": "x",
        "question_number": "1",
        "flores_passage": "ગુજરાત ભારતનું એક રાજ્ય છે.",
        "question": "ગુજરાત શું છે?",
        "mc_answer1": "રાજ્ય",
        "mc_answer2": "દેશ",
        "mc_answer3": "શહેર",
        "mc_answer4": "નદી",
        "correct_answer_num": "1",
    }
    it = parse_row(row)
    assert it["answer_idx"] == 0, it
    assert len(it["choices"]) == 4
    ctx = format_prompt(it, with_choices=False)
    assert "ગુજરાત" in ctx
    print(f"selftest OK: answer_idx={it['answer_idx']} choices={len(it['choices'])} ctx_chars={len(ctx)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=None)
    ap.add_argument("--out", dest="outp", default=None)
    args = ap.parse_args()

    if args.inp:
        n = convert_file(Path(args.inp), Path(args.outp))
        print(f"converted {n} rows -> {args.outp}")
    else:
        _selftest()


if __name__ == "__main__":
    main()
