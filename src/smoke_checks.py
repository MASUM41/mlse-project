"""Small assertions used by scripts/06_smoke.sh. Exit 0 = pass.

  belebele_acc <json> <min>       English Belebele accuracy above <min>
  belebele_letters <json> <max>   fraction of items with no letter in top-k below <max>
  bpb_en <json>                   English BPB inside sanity range (+-0.3 slack for small models)
  ttft <csv>                      TTFT p50 < e2e p50 at every level (streaming works)
  truncation <csv> <max>          truncation rate below <max> at every level
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))


def main(argv: list[str]) -> bool:
    kind, path = argv[0], argv[1]
    if kind.startswith("belebele") or kind == "bpb_en":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if kind == "belebele_acc":
            return d["belebele"]["eng_Latn"]["accuracy"] > float(argv[2])
        if kind == "belebele_letters":
            b = d["belebele"]["eng_Latn"]
            return b["no_letter_in_topk"] < float(argv[2]) * b["n"]
        from utils import load_config

        lo, hi = load_config("thresholds")["sanity"]["bpB_english_expected_range"]
        return lo - 0.3 <= d["bpb"]["eng_Latn"]["bpb"] <= hi + 0.3
    import pandas as pd

    df = pd.read_csv(path)
    if kind == "ttft":
        return bool((df.ttft_p50 < df.e2e_p50).all())
    if kind == "truncation":
        return bool((df.truncation_rate < float(argv[2])).all())
    raise SystemExit(f"unknown check {kind}")


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1:]) else 1)
