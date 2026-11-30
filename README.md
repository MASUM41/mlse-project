# gujarati-24gb

Gujarati vs English under a hard 24 GB GPU limit. **Nothing is trained or
fine-tuned.** Pretrained models are downloaded, quantized (one-shot
post-training), and measured.

**Question.** On one GPU with a fixed memory budget, as model size shrinks and
weights are quantized harder, what breaks first for Gujarati — memory, latency,
or quality? Is that different from English?

## Environment (this machine, verified)

| | |
|---|---|
| Primary GPU | RTX 4090, 24 GB, driver 610.88, CUDA 13.3, sm_89 |
| CPU-side Python | native Windows, 3.13.15, torch 2.11.0+cu128, transformers 5.16.1 |
| GPU-side Python | **WSL2 Ubuntu 26.04** (vLLM has no Windows wheel; WSL GPU passthrough works) |
| vLLM | 0.34.0 (install in WSL2, Python 3.11/3.12) |
| Secondary GPU | RTX 5080 16 GB — **not installed yet** (section 9 arithmetic-only) |

## Two hard constraints

1. **GPU work runs in WSL2, not native Windows.** vLLM ships `manylinux` wheels
   only. Native Windows Python handles Exp 1 + stats + plots; everything on GPU
   runs in WSL2.
2. **The 4090 must be headless for memory/latency claims.** In WDDM display mode
   the desktop already consumes ~5 GB, which would make the 24 GB budget a lie.
   `scripts/01_env_check.sh` prints idle VRAM; a run is only valid if idle
   < 1 GB (see `configs/thresholds.yaml: headless_max_idle_gb`).

## Layout

```
configs/   models.yaml experiments.yaml thresholds.yaml
data/      raw/ processed/             (downloaded; not committed)
src/       tokenizers_eval.py memory.py quality.py serve_bench.py quantize.py stats.py utils.py
scripts/   01_env_check 02_download_data 03_serving 04_quality_grid 05_calibration
results/   raw/ (append-only) tables/
notebooks/ 01_token_inflation 02_plots 03_decision_table
figures/ report/ logs/
```

## Order of work (section 12)

```bash
# 1. environment (WSL2 for GPU parts)
bash scripts/01_env_check.sh

# 2. data (needs HF_TOKEN; gated repos need "Agree to access" clicked)
bash scripts/02_download_data.sh

# 3. Experiment 1 (CPU) + Experiment 2 (arithmetic)
python src/tokenizers_eval.py
python src/memory.py

# 4. smoke test — every gate must PASS before any long run (WSL2, ~10 min)
bash scripts/06_smoke.sh qwen2.5-1.5b

# 5. INT4 calibration sets (Wikipedia en/gu, 128 x 2048 tokens each)
python src/build_calibration.py

# 6. quantize + quality grid (resumable; skips finished cells)
QUANTS="bf16 fp8" bash scripts/04_quality_grid.sh qwen2.5-1.5b   # cheap first pass
bash scripts/04_quality_grid.sh                                  # full grid

# 7. serving per cell (needs the quantized checkpoint from step 6)
bash scripts/03_serving.sh qwen2.5-7b bf16
bash scripts/03_serving.sh qwen2.5-7b int4
bash scripts/03_serving.sh qwen2.5-7b bf16 fp8    # FP8 KV-cache ablation

# 8. calibration-language ablation (H5), then verdicts + report
bash scripts/05_calibration.sh qwen2.5-7b
python src/verdicts.py && python src/decision_table.py && python src/build_report.py
```

Naming: serving tags and quality outputs both use `<size>_<quant>` (e.g.
`qwen2.5-7b_int4`); the decision table joins on that.

## Reproducibility (section 13)

- Every number traces to a file in `results/raw/` with a manifest in `logs/`.
- Seeds, prompts, few-shot examples, thresholds, and package versions are in the repo.
- Tables/figures are always regenerated from `results/raw/` — nothing hand-typed.
- Failures and dead ends (OOMs, kernel errors, broken quants) are part of the finding
  and go in `logs/` and the report.

## Secrets

`HF_TOKEN` is read from the environment only. Never commit it. Grab a **Read**
token from https://huggingface.co/settings/tokens, click "Agree to access" on the
FLORES/Belebele dataset pages, then set it in your shell (`$env:HF_TOKEN` on
Windows, `export HF_TOKEN` in WSL).
