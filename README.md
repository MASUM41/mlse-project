# Gujarati vs English under a 24 GB GPU limit

**Repo:** `MASUM41/mlse-project` (branch `master`)
**Hardware:** one RTX 4090 (24 GB, sm_89), WSL2 Ubuntu, vLLM 0.34, llmcompressor.

> Nothing is trained or fine-tuned. Pretrained models are downloaded, quantized
> (one-shot post-training), and measured. Every hypothesis was frozen **before**
> any experiment ran.

---

## 1. Problem statement & approach

**Question.** On one GPU with a fixed 24 GB memory budget, as model size shrinks
and weights are quantized harder, **what breaks first for Gujarati — memory,
latency, or quality — and is that different from English?**

Gujarati is a low-resource language. The suspicion going in is that it pays a
"token tax": a Gujarati sentence becomes far more tokens than the same English
sentence, and since GPU cost scales with tokens, Gujarati users may silently get
worse latency and fewer concurrent users. Whether **quality** (translation,
comprehension) also degrades *specifically* under quantization was the open question.

**Approach.** Answer with **five pre-registered, falsifiable hypotheses** whose
pass/fail rules were frozen in `configs/thresholds.yaml` before any data existed.
Null results count as findings.

| # | Hypothesis |
|---|---|
| H1 | Gujarati costs >2× the tokens of English, with a large spread between tokenizers |
| H2 | Gujarati uses proportionally more KV cache, so fewer requests fit concurrently |
| H3 | Per-sentence latency is worse for Gujarati by roughly the token ratio |
| H4 | Quantization degrades Gujarati more than English (relative drop) |
| H5 | English calibration data hurts Gujarati more than Gujarati calibration data |

---

## 2. Repo structure

```
gujarati-24gb/
├── configs/
│   ├── thresholds.yaml        # PASS/FAIL rules for H1-H5 (frozen before results)
│   ├── models.yaml            # model registry + grid sizes (14B marked 'future')
│   └── experiments.yaml       # prompt templates, decode, data, serving, GPUs
├── data/
│   ├── raw/                   # downloads (FLORES, Belebele)
│   └── processed/             # aligned en/gu text, Belebele MCQ, calibration sets
├── src/
│   ├── tokenizers_eval.py     # E1: tokenizer inflation
│   ├── memory.py              # E2: KV/memory arithmetic + vLLM KV validation
│   ├── serve_bench.py         # E3: streaming serving benchmark
│   ├── quality.py             # E4: BPB, Belebele, chrF (vLLM + HF backends)
│   ├── quantize.py            # llmcompressor fp8/int8/int4
│   ├── build_calibration.py   # calibration-set builder (equal-token sets)
│   ├── verdicts.py            # H1-H5 verdicts (paired bootstrap)
│   ├── decision_table.py      # join everything into the decision table
│   ├── stats.py               # paired bootstrap, CIs of differences
│   └── utils.py               # manifests, seeding, machine tagging
├── scripts/
│   ├── 06_smoke.sh            # end-to-end gate before any long run
│   ├── master_run.sh          # the offline overnight driver (resumable)
│   ├── run_chrf.sh            # chrF pass over the quality grid
│   ├── status_bar.sh / status_chrf.sh  # read-only progress bars
│   └── wsl_*.sh               # env setup, toolchain (no-sudo gcc via micromamba)
├── results/
│   ├── raw/                   # 12 quality JSONs, 54 serving CSVs (append-only)
│   └── tables/                # verdicts, decision table, tokenizer summaries
├── figures/                   # generated plots
├── report/
│   ├── report.md              # auto-generated full report
│   └── summary.md             # narrative final summary
└── logs/                      # per-run manifests + run logs
```

---

## 3. Methodology

- **Family:** Qwen2.5-**Instruct** at **1.5B / 3B / 7B** (bf16 fits 24 GB). Instruct
  chosen because base models do not terminate (≈100% truncation).
- **Quants:** bf16, fp8, int8, int4 (GPTQ), via **llmcompressor → vLLM**, one library
  so the serving engine is not a confound.
- **Budget:** `gpu_memory_utilization = 0.90` (~22 GB), GPU headless, greedy decoding
  (temperature 0), fixed seeds.
- **Experiments:**
  - **E1 Tokenizers** — tokens/sentence gu vs en across 8 tokenizers.
  - **E2 Memory** — `kv = 2·layers·kv_heads·head_dim·bytes` → predicted concurrency.
  - **E3 Serving** — streaming benchmark, concurrency sweep, natural + length-matched.
  - **E4 Quality** — BPB (bits/byte), Belebele accuracy, chrF++ en↔gu (FLORES).
  - **E5 Calibration ablation** — INT4 with en/gu/mix calibration (equal token counts).
- **Stats:** paired bootstrap (same resample indices for baseline and candidate),
  95% CI of the **difference**.

---

## 4. Analysis

| H | Verdict | Evidence |
|---|---|---|
| **H1** | ✅ PASS | gu/en token ratio 6.9–12.4× (median 8.69×); Indic tokenizers 1.2× |
| **H2** | ✅ PASS | predicted concurrency gu ≈ 0.178× en; 7B preemptions at c128 vs fp8 c256 |
| **H3** | ✅ PASS (9/9) | latency ratio ≈ token ratio (ratio-of-ratios ≈ 0.95) |
| **H4** | 🟡 MIXED | gu degrades more in only 1/9 chrF comparisons; floor effect |
| **H5** | ✅ PASS (weak) | gu-calib Belebele 0.554 vs en-calib 0.520, CI excludes 0 |

---

## 5. Results

### Tokenizer inflation (E1)
| Tokenizer | Median gu/en | Note |
|---|---|---|
| IndicBERT-v2 | **1.19×** | best |
| Sarvam | 1.22× | |
| XLM-RoBERTa | 1.42× | |
| **Qwen2.5** (used) | **6.88×** | our cost |
| Mistral | 8.69× | |
| GPT-2 byte-level | 12.36× | 87% of gu tokens are fragments |

### Serving (E3) — en→gu
| Model | e2e p95 @ c1 | runaway | thr @ c128 | preemptions |
|---|---|---|---|---|
| 1.5B bf16 | 8.7 s | 60% | 8.2 req/s | none |
| 3B bf16 | 15.7 s | 62% | 4.7 req/s | 256 |
| **7B bf16** | **32.4 s** | **26%** | 3.3 req/s | 128 |
| 7B fp8 | 22.6 s | 24% | 4.7 req/s | 256 |
| 7B int4 | 12.1 s | 26% | 4.8 req/s | none |

Small models ramble (60–62% hit the cap); 7B is well-behaved (26%). FP8 relieves memory pressure measurably.

### Quality (E4)
**chrF++ (en→gu / gu→en):**
| Model | bf16 | fp8 | int8 | int4 |
|---|---|---|---|---|
| 1.5B | 11.1 / 27.4 | 11.4 / 27.0 | 11.1 / 27.2 | 11.3 / 25.1 |
| 3B | 16.3 / 41.0 | 16.6 / 40.9 | 16.4 / 41.3 | 14.8 / 38.6 |
| 7B | 24.5 / 48.1 | 24.6 / 47.8 | 24.5 / 48.0 | 23.3 / 46.8 |

**Belebele (en / gu, chance 0.25):**
| Model | bf16 | int4 |
|---|---|---|
| 1.5B | 0.814 / 0.373 | 0.674 / 0.333 |
| 3B | 0.898 / 0.494 | 0.864 / 0.464 |
| 7B | 0.914 / 0.573 | 0.907 / 0.552 |

**BPB (en / gu, lower better):**
| Model | bf16 | int4 |
|---|---|---|
| 1.5B | 0.874 / 0.951 | 0.930 / 1.008 |
| 3B | 0.844 / 0.912 | 0.872 / 0.937 |
| 7B | 0.808 / 0.910 | 0.832 / 0.926 |

---

## 6. Verdict (the answer)

**Memory and latency break first for Gujarati — via token count, not quality.**

- **H1, H2, H3: confirmed.** The ~7–9× token inflation directly produces ~7×
  per-sentence latency and ~5.6× fewer concurrent Gujarati users.
- **H4: mixed.** Quantization does **not** specifically punish Gujarati more than
  English; because Gujarati's baseline is already low (near the 0.25 Belebele floor),
  it has *less room to fall* — a floor effect.
- **H5: weakly confirmed.** English calibration hurts Gujarati; calibrate with
  Gujarati or mixed text.

**The single biggest lever is the tokenizer, not the model size.** An Indic-focused
tokenizer cuts the inflation from ~7–12× to ~1.2×, which would relax memory,
latency, and concurrency simultaneously — more than any quantization choice.

---

## Reproduce

```bash
git clone https://github.com/MASUM41/mlse-project.git
```

Everything needed to check the results is committed: `results/raw/` (12 quality
JSONs with BPB/Belebele/chrF, 54 serving CSVs), `results/tables/`, `report/`,
`figures/`.

**CPU-only quick check (no GPU, ~5 min):**

```bash
python src/tokenizers_eval.py --data-dir data/processed/belebele_flores --tag belebele_flores
python src/verdicts.py        # prints H1/H2 verdicts from the tables
```

**Full GPU rerun (WSL2, offline, weights cached):**

```bash
bash scripts/06_smoke.sh qwen2.5-1.5b     # gate: must print ALL GATES PASS
SKIP_14B=1 bash scripts/launch_master.sh  # overnight grid (resumable)
bash scripts/run_chrf.sh                  # chrF pass (needs FLORES access)
python src/verdicts.py && python src/decision_table.py && python src/build_report.py
python scripts/analysis_figures.py        # latency + quality-vs-quant figures
```

Progress bars (read-only, safe to rerun): `bash scripts/status_bar.sh`,
`bash scripts/status_chrf.sh`.

## Future work & limitations (documented, not run)
- **chrF++ not yet checked against human judgement.** The blind rating sheet is
  ready (`results/tables/rating_sheet.csv`: 40 FLORES sentences × 3 models, A/B/C
  hidden; chrF per item in `results/tables/rating_chrf_scores.csv`). Next step:
  two Gujarati speakers rate 1–5, then report Spearman ρ against sentence chrF.
- **Error bars on figures.** Quality verdicts (H4/H5) use paired-bootstrap 95% CIs
  (`results/tables/hypotheses_verdict_detail.json`), but figures 03/04 plot point
  estimates only. Latency used 2 repeats (c ≤ 32) and 1 repeat (c ≥ 64); more
  repeats would give latency error bars.
- Wikipedia calibration sets, FP8 KV-cache ablation (needs nvcc), 14B, RTX 5090.

## Environment
RTX 4090 24 GB (sm_89) · WSL2 Ubuntu 26.04 · Python 3.12 · torch 2.14+cu130 ·
vLLM 0.34.0 · llmcompressor 0.15 · GCC 16.2 (micromamba, no sudo).
