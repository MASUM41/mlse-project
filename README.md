# gujarati-24gb

Gujarati vs English under a hard 24 GB GPU limit. **Nothing is trained or
fine-tuned.** Pretrained models are downloaded, quantized (one-shot
post-training), and measured.

**Question.** On one GPU with a fixed memory budget, as model size shrinks and
weights are quantized harder, what breaks first for Gujarati   memory, latency,
or quality? Is that different from English?

## Environment (this machine, verified)

| | |
|---|---|
| Primary GPU | RTX 4090, 24 GB, driver 610.88, CUDA 13.3, sm_89 |
| CPU-side Python | native Windows, 3.13.15, torch 2.11.0+cu128, transformers 5.16.1 |
| GPU-side Python | **WSL2 Ubuntu 26.04** (vLLM has no Windows wheel; WSL GPU passthrough works) |
| vLLM | 0.34.0 (install in WSL2, Python 3.11/3.12) |
| Secondary GPU | RTX 5080 16 GB   **not installed yet** (section 9 arithmetic-only) |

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

# 4. serving benchmark (WSL2; launch vLLM first   script does it)
bash scripts/03_serving.sh Qwen/Qwen2.5-7B qwen7b

# 5. quantization + quality grid
python src/quantize.py --model Qwen/Qwen2.5-7B --method fp8 --out models/qwen2.5-7b-fp8
bash scripts/04_quality_grid.sh
```

## Reproducibility (section 13)

- Every number traces to a file in `results/raw/` with a manifest in `logs/`.
- Seeds, prompts, few-shot examples, thresholds, and package versions are in the repo.
- Tables/figures are always regenerated from `results/raw/`   nothing hand-typed.
- Failures and dead ends (OOMs, kernel errors, broken quants) are part of the finding
  and go in `logs/` and the report.

## Secrets

`HF_TOKEN` is read from the environment only. Never commit it. Grab a **Read**
token from https://huggingface.co/settings/tokens, click "Agree to access" on the
FLORES/Belebele dataset pages, then set it in your shell (`$env:HF_TOKEN` on
Windows, `export HF_TOKEN` in WSL).
.
