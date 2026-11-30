"""Exit 0 if a (size, quant) cell's weights fit the 4090 budget, else 1.

Usage: python src/fits.py qwen2.5-14b bf16
Same arithmetic as memory.py, so scripts and the memory table agree.
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from memory import budget_gb_for, weights_bytes  # noqa: E402
from utils import load_config  # noqa: E402


def fits(size: str, quant: str, activation_gb: float = 1.5) -> bool:
    m = load_config("models")["models"][size]
    e = load_config("experiments")
    budget = budget_gb_for(float(e["gpus"]["rtx_4090"]["vram_gb"]), e["serving"]["vllm"]["gpu_memory_utilization"])
    return weights_bytes(m["params_b"], quant) / 1e9 + activation_gb < budget


if __name__ == "__main__":
    sys.exit(0 if fits(sys.argv[1], sys.argv[2]) else 1)
