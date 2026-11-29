"""Preflight: refuse to run GPU experiments until the GPU is truly free.

Enforces the headless requirement from configs/thresholds.yaml. A run is
INVALID for memory/latency claims if idle VRAM exceeds `headless_max_idle_gb`.
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from utils import gpu_info, load_config  # noqa: E402

EXPLAIN = """
------------------------------------------------------------------
HEADLESS CHECK FAILED
------------------------------------------------------------------
The GPU still has {used_mib} MiB in use (limit {limit_mib} MiB).

The desktop is being drawn on this GPU, so ~5 GB of its VRAM is
already consumed before any experiment starts. That makes the 24 GB
budget a lie and every memory/concurrency number wrong.

FIX: plug the monitor cable into the MOTHERBOARD video port
(the vertical HDMI/DisplayPort in the back-panel cluster), NOT the
graphics card. Then re-run this preflight.

Verify with:  nvidia-smi --query-gpu=memory.used --format=csv
------------------------------------------------------------------
"""


def check(strict: bool = True) -> int:
    thr = load_config("thresholds")
    limit_gb = thr["memory"]["headless_max_idle_gb"]
    limit_mib = limit_gb * 1024

    gpus = gpu_info()
    if not gpus:
        print("nvidia-smi unavailable — cannot verify headless state.")
        return 2 if strict else 0

    ok = True
    for g in gpus:
        used = g.get("memory_used_mib")
        total = g.get("memory_total_mib")
        if used is None:
            continue
        status = "OK" if used <= limit_mib else "FAIL"
        print(f"[{status}] GPU {g['index']} {g['name']}: {used} MiB / {total} MiB used")
        if used > limit_mib:
            ok = False
            print(EXPLAIN.format(used_mib=used, limit_mib=int(limit_mib)))

    if ok:
        print(f"Headless check passed (limit {limit_mib:.0f} MiB). Safe to run.")
        return 0
    return 1 if strict else 0


if __name__ == "__main__":
    strict = "--warn-only" not in sys.argv
    raise SystemExit(check(strict=strict))
