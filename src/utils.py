"""Shared utilities: config loading, seeding, run manifests (section 1 / 13).

Every experiment writes a manifest so each number in the report traces to a
file in results/raw/ with model id, quant, dtype, GPU, driver, CUDA, torch,
vllm versions, git hash, and date.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Project paths (repo root = parent of src/)
ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
TABLES_DIR = RESULTS_DIR / "tables"
LOGS_DIR = ROOT / "logs"
FIGURES_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "report"


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------
def load_config(name: str) -> dict[str, Any]:
    """Load configs/<name>.yaml -> dict."""
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Seeding (section 1: fixed seeds everywhere)
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Environment manifest
# ---------------------------------------------------------------------------
def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30, check=False
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        return None
    return None


def git_hash() -> str | None:
    for cmd in (["git", "rev-parse", "HEAD"], ["git", "-C", str(ROOT), "rev-parse", "HEAD"]):
        h = _run(cmd)
        if h:
            return h
    return None


def gpu_info() -> list[dict[str, Any]]:
    """Query nvidia-smi for name, driver, and memory. Empty list if unavailable."""
    q = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total,memory.used,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    if not q:
        return []
    gpus = []
    for line in q.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            gpus.append(
                {
                    "index": int(parts[0]) if parts[0].isdigit() else parts[0],
                    "name": parts[1],
                    "driver": parts[2],
                    "memory_total_mib": _to_int(parts[3]),
                    "memory_used_mib": _to_int(parts[4]),
                    "compute_capability": parts[5] if len(parts) > 5 else None,
                }
            )
    return gpus


def _to_int(s: str) -> int | None:
    try:
        return int(float(s))
    except Exception:
        return None


def package_versions() -> dict[str, str | None]:
    vers: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for mod in ("torch", "vllm", "transformers", "datasets", "llmcompressor", "sacrebleu", "numpy", "scipy"):
        try:
            m = __import__(mod)
            vers[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            vers[mod] = None
    try:
        import torch

        vers["cuda_available"] = torch.cuda.is_available()
        vers["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            vers["device_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return vers


def build_manifest(
    experiment: str,
    **extra: Any,
) -> dict[str, Any]:
    """Assemble a run manifest. Add experiment-specific keys via **extra."""
    man = {
        "experiment": experiment,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_hash": git_hash(),
        "gpus": gpu_info(),
        "versions": package_versions(),
    }
    man.update(extra)
    return man


def write_manifest(name: str, manifest: dict[str, Any]) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    path = LOGS_DIR / f"{name}.manifest.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    return path


def current_machine() -> str:
    """Which machine this process is on: 'A' (4090) or 'B' (5090).

    Set env MACHINE=A|B; defaults to A. Used to tag every raw row so the
    decision table never mixes latency across machines (section 9).
    """
    return os.environ.get("MACHINE", "A").strip().upper() or "A"


def latency_reportable() -> bool:
    """Only machine A's latency numbers feed the study's claim (section 9)."""
    return current_machine() == "A"


def _tag_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    m = current_machine()
    lr = latency_reportable()
    for r in rows:
        r.setdefault("machine", m)
        r.setdefault("latency_reportable", lr)
    return rows


def write_raw_csv(name: str, rows: list[dict[str, Any]]) -> Path:
    """Append-only raw results (section 13: nothing hand-typed)."""
    import pandas as pd

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}.csv"
    pd.DataFrame(_tag_rows(list(rows))).to_csv(path, index=False)
    return path


def write_raw_json(name: str, obj: Any) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str, ensure_ascii=False)
    return path


def best_corpus_tag() -> str:
    """Preferred Exp 1 corpus: canonical FLORES > Belebele FLORES passages > OPUS-100."""
    for tag in ("flores", "belebele_flores", "opus100"):
        if (RAW_DIR / f"tokenizers_{tag}.csv").exists():
            return tag
    return "flores"


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def gpu_memory_snapshot() -> dict[str, Any]:
    """torch-level memory snapshot for HF runs (section 4 measured validation)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        return {
            "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "max_memory_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
        }
    except Exception:
        return {}


class Timer:
    """Context manager returning elapsed seconds in .elapsed."""

    def __init__(self) -> None:
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.elapsed = time.perf_counter() - self._t0


if __name__ == "__main__":
    man = build_manifest("selftest")
    print(json.dumps(man, indent=2, default=str))
    print("write_manifest ->", write_manifest("selftest", man))
