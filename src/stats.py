"""Statistics: paired bootstrap for quality metrics (section 6).

The headline claim ("Gujarati degrades more than English") is only supported if
the 95% CI of (relative_drop_gu - relative_drop_en) excludes 0. Resampling uses
the SAME indices for baseline and quantized model (paired design).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np


def _boot_means(x: np.ndarray, n_resamples: int, rng, chunk: int = 1000) -> np.ndarray:
    """Vectorised bootstrap means, chunked to bound memory (n_resamples x n ints)."""
    n = x.shape[0]
    out = np.empty(n_resamples, dtype=float)
    for a in range(0, n_resamples, chunk):
        b = min(a + chunk, n_resamples)
        out[a:b] = x[rng.integers(0, n, size=(b - a, n))].mean(axis=1)
    return out


@dataclass
class CI:
    mean: float
    ci_low: float
    ci_high: float
    n: int

    def as_dict(self) -> dict:
        return asdict(self)


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    n_resamples: int = 5000,
    ci: float = 0.95,
    higher_is_better: bool = True,
    seed: int = 0,
) -> CI:
    """95% CI of the DIFFERENCE (candidate - baseline), paired over items.

    higher_is_better: for accuracy/chrF True (drop = baseline - candidate);
    for BPB/latency set False (drop = candidate - baseline).
    """
    a = np.asarray(baseline, dtype=float)
    b = np.asarray(candidate, dtype=float)
    assert a.shape == b.shape, "paired bootstrap requires equal-length arrays"
    n = a.shape[0]
    rng = np.random.default_rng(seed)
    diff = b - a
    diffs = _boot_means(diff, n_resamples, rng)
    lo = float(np.percentile(diffs, (1 - ci) / 2 * 100))
    hi = float(np.percentile(diffs, (1 + ci) / 2 * 100))
    return CI(mean=float(diff.mean()), ci_low=lo, ci_high=hi, n=n)


def relative_drop(baseline_mean: float, candidate_mean: float, higher_is_better: bool = True) -> float:
    """Relative drop of candidate vs baseline. Positive = degradation."""
    if baseline_mean == 0:
        return float("nan")
    raw = (baseline_mean - candidate_mean) if higher_is_better else (candidate_mean - baseline_mean)
    return raw / baseline_mean


def paired_bootstrap_gap(
    baseline_gu: Sequence[float],
    candidate_gu: Sequence[float],
    baseline_en: Sequence[float],
    candidate_en: Sequence[float],
    n_resamples: int = 5000,
    ci: float = 0.95,
    higher_is_better: bool = True,
    seed: int = 0,
) -> dict:
    """CI of (rel_drop_gu - rel_drop_en). H4 supported iff ci_low > 0.

    Per-language arrays need not be the same length (gu vs en sentences differ),
    so each language is resampled by its own block on shared resample indices
    built per language. Relative drops use per-language baselines.
    """
    use_gu = np.asarray(candidate_gu, dtype=float) - np.asarray(baseline_gu, dtype=float)
    use_en = np.asarray(candidate_en, dtype=float) - np.asarray(baseline_en, dtype=float)
    sign = -1.0 if higher_is_better else 1.0  # positive => degradation

    base_gu = float(np.asarray(baseline_gu, dtype=float).mean())
    base_en = float(np.asarray(baseline_en, dtype=float).mean())
    rng = np.random.default_rng(seed)
    gaps = (_boot_means(use_gu, n_resamples, rng) * sign / base_gu
            - _boot_means(use_en, n_resamples, rng) * sign / base_en)
    lo = float(np.percentile(gaps, (1 - ci) / 2 * 100))
    hi = float(np.percentile(gaps, (1 + ci) / 2 * 100))
    return {
        "mean_gap": float(gaps.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "supports_gu_worse": lo > 0.0,
        "n_resamples": n_resamples,
        "ci": ci,
    }


def summarize(values: Sequence[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "n": int(a.shape[0]),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    base = rng.normal(40, 5, 1012)
    cand = base - rng.normal(1.5, 1, 1012)
    ci = paired_bootstrap_ci(base, cand, higher_is_better=True, seed=0)
    print("paired drop CI:", ci.as_dict())
    chip = paired_bootstrap_gap(
        base, base - rng.normal(1.5, 1, 1012),
        base, base - rng.normal(1.0, 1, 1012),
        seed=0,
    )
    print("gu-vs-en gap:", chip)
