"""Run only the grid cells assigned to this machine (section 9 sharding).

Reads configs/experiments.yaml `machines` block. Machine A runs 1.5B+3B,
machine B runs 7B+14B. Tags every output with the machine so the decision table
never mixes latency across machines.

Usage:
    MACHINE=A python src/run_shard.py --dry-run
    MACHINE=B python src/run_shard.py
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import load_config  # noqa: E402

ROOT = SRC.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default=None, help="A or B (default: env MACHINE or A)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    machine = (args.machine or os.environ.get("MACHINE", "A")).upper()
    exp_cfg = load_config("experiments")
    machines = exp_cfg["machines"]
    if machine not in machines:
        raise SystemExit(f"unknown machine {machine}; expected one of {list(machines)}")
    cfg = machines[machine]
    models = cfg["models"]
    quants = ["bf16", "fp8", "int8", "int4"]

    print(f"machine={machine} gpu={cfg['gpu']} vram={cfg['vram_gb']}GB latency_reportable={cfg['latency_reportable']}")
    print(f"models={models}")
    print(f"cells={len(models) * len(quants)}")

    # model id lookup
    models_cfg = load_config("models")
    env = dict(os.environ, MACHINE=machine)

    for m in models:
        hf_id = models_cfg["models"][m]["hf_id"]
        for q in quants:
            out = f"quality_m{machine}_{m}_{q}"
            cmd = [sys.executable, "-m", "src.quality", "--model", hf_id, "--quant", q,
                   "--metrics", "bpb", "chrf", "belebele", "--out", out]
            print("  ", " ".join(cmd))
            if not args.dry_run:
                subprocess.run(cmd, env=env, cwd=str(ROOT))


if __name__ == "__main__":
    main()
