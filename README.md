# Gujarati vs English under a 24 GB GPU limit

**Repo:** `MASUM41/mlse-project` (branch `master`) · **Hardware:** one RTX 4090 (24 GB, sm_89), WSL2, vLLM 0.34, llmcompressor

> **One-line answer:** on a 24 GB GPU, Gujarati breaks first on **latency and memory, through
> token count**, not on quality. Fix the tokenizer before touching model size or quantization.

Presentation order: [1 Context](#1-context) → [2 Setup](#2-experimental-setup) →
[3 Findings](#3-key-findings) → [4 Recommendations](#4-recommendations) →
[5 Demo](#5-demo-one-command) → [6 Limitations](#6-limitations--future-work) → [Q&A](#7-qa-backup)

---

## 1. Context

- Gujarati: ~55M speakers, low-resource for LLMs. Tokenizers are trained mostly on English.
- **Token tax:** the same sentence becomes many more tokens in Gujarati. GPU cost (KV-cache memory,
  decode steps) scales with tokens, so Gujarati users may silently get slower answers and fewer seats.
- **Question:** on **one 24 GB GPU**, as models shrink and are quantized harder, **what breaks first for
  Gujarati (memory, latency or quality), and is it different from English?**
- Nothing is trained. Pretrained models are downloaded, quantized (one-shot, post-training) and measured.

---

## 2. Experimental setup

**Five pre-registered, falsifiable hypotheses.** Pass/fail rules were frozen in
[`configs/thresholds.yaml`](configs/thresholds.yaml) **before any data existed**. Null results count.

| # | Hypothesis | Pre-registered pass rule |
|---|---|---|
| H1 | Gujarati costs far more tokens than English | median gu/en ratio > 2.0 **and** spread across tokenizers > 0.5 |
| H2 | Gujarati needs more KV cache, so fewer requests fit | concurrency(gu)/concurrency(en) < 0.9 in > 50% of configs |
| H3 | Per-sentence latency is worse by ~the token ratio | latency ratio ÷ token ratio within [0.7, 1.3] |
| H4 | Quantization hurts Gujarati more than English | 95% CI of (rel. drop gu − rel. drop en) excludes 0 |
| H5 | English calibration hurts Gujarati more than Gujarati calibration | 95% CI of the gap excludes 0 |

| | |
|---|---|
| **Baseline** | Qwen2.5-Instruct, **bf16**, **English** |
| **Varied** | model size (1.5B / 3B / 7B) · quant (bf16 / fp8 / int8 / int4-GPTQ) · language & direction (en→gu, gu→en) · concurrency (1 → 256) · calibration language (en / gu / mix) |
| **Held fixed** | one RTX 4090, `gpu_memory_utilization = 0.90` (~22 GB), one quant library (llmcompressor → vLLM), greedy decoding (temp 0), same prompts & chat template, seed 0, fully offline |
| **Controls** | **length-matched** synthetic prompts (same token count, both languages) separate *language* from *length*; truncated ("runaway") outputs classified and reported separately |
| **Statistics** | **paired bootstrap** (5,000 resamples, same indices for baseline and candidate) → 95% CI of the *difference*; latency 2 repeats (c ≤ 32), 1 repeat (c ≥ 64) |

### Quantization levels

| Level | Method (llmcompressor) | What is compressed | Calibration data? |
|---|---|---|---|
| bf16 | none (baseline) | 16-bit weights | — |
| fp8 | `FP8_DYNAMIC` | 8-bit float weights; activations quantized on the fly | no |
| int8 | `W8A16`, round-to-nearest | 8-bit integer weights, 16-bit activations | no |
| int4 | **GPTQ** `W4A16`, group size 128 | 4-bit integer weights | yes: en+gu mix (E5 varies it) |

`lm_head` stays bf16 at every level. All checkpoints are served by the same vLLM build.

### The five experiments

E1's token counts drive E2's memory model, E3 measures it live, E4 checks whether quality pays too,
and E5 asks whether the int4 recipe itself is biased.

#### E1: Tokenizer inflation (H1)

**Hypothesis:** Gujarati costs far more tokens than English.
Pass if: `median(r) > 2.0` and `spread > 0.5`

**Experiment:** 488 passages, each in English and Gujarati, run through 8 tokenizers.
Replicated on 2,000 OPUS-100 sentence pairs.

**Key part: what we measure**

`r = tokens(gu) / tokens(en)`, per passage, per tokenizer

- Report the median of `r` per tokenizer.
- `spread = p95 − p5` of the per-tokenizer medians.
- Round-trip check: `decode(encode(x)) = x`. If it fails, that tokenizer is excluded.

**Result**

| Tokenizer | median r |
|---|---|
| Sarvam | 1.22 |
| **Qwen2.5 (ours)** | **6.88** |
| Mistral | 8.69 |
| Phi-3 | 10.01 |
| GPT-2 | 12.36 |

`median = 8.69 > 2.0`, `spread = 10.09 > 0.5`

**Verdict: PASS.** The tax comes from the tokenizer, not the language: Sarvam is 1.2×, Qwen is 6.9×.

<sub>Code: `src/tokenizers_eval.py` → `results/raw/tokenizers_*.csv`, `exp1_summary_*.json`</sub>

#### E2: Memory model (H2)

**Hypothesis:** Gujarati needs more KV cache per request, so fewer requests fit on the GPU.
Pass if: `conc(gu) / conc(en) < 0.9` in more than 50% of configs.

**Experiment:** Compute from each model's config how many requests fit in the 24 GB budget, then check against vLLM.

**Key part: what we compute**

```
KV per token = 2 · layers · kv_heads · head_dim · bytes
7B bf16:       2 · 28 · 4 · 128 · 2 = 57,344 B

KV pool  = 0.90 · 24 GB − weights = 6.4 GB
max conc = pool / (tokens per request · KV per token)
```

| | tokens/request | KV per request | max conc |
|---|---|---|---|
| English | 66 + 40 | 6 MB | 256 (scheduler cap) |
| Gujarati | 317 + 280 | 34 MB | 188 |

**Result:** `conc(gu) / conc(en) = 0.178`, the same in every config.

**Verdict: PASS, but the rule can't fail.** The ratio is just the token ratio pushed through arithmetic.
The real test is E3's preemptions.

<sub>Code: `src/memory.py` → `results/raw/memory_model.csv`, `memory_validation_*.csv`</sub>

#### E3: Serving benchmark (H3)

**Hypothesis:** Latency is worse for Gujarati by about the token ratio.
Pass if: `(lat_gu / lat_en) / (tok_gu / tok_en) ∈ [0.7, 1.3]`

**Experiment:** vLLM server, translate passages in both directions, concurrency 1 → 256,
9 configs (3 sizes × bf16 / fp8 / int4). Control: synthetic 128-in / 64-out prompts in both languages.

**Key part: what we measure**

`e2e = TTFT + n_out · TPOT`

Only requests that stopped on their own are counted. Runaway outputs are reported separately.

**Result**

| 7B bf16 | value |
|---|---|
| lat ratio | 6.23 |
| token ratio | 6.52 |
| ratio of ratios | **0.955** |

- All 9 configs land between 0.886 and 0.955.
- Control (same token count): 1.017 s vs 1.018 s, so the cost is length, not language.
- Preemptions start at c128 (bf16) and c256 (fp8).

**Verdict: PASS 9/9.**

<sub>Code: `src/serve_bench.py`, `scripts/03_serving.sh` → 54 × `results/raw/serving_*.csv`; `src/analyze_runaway.py`</sub>

#### E4: Quality grid (H4)

**Hypothesis:** Quantization hurts Gujarati more than English.
Pass if: 95% CI of `(d_gu − d_en)` excludes 0, where `d = (m_bf16 − m_quant) / m_bf16`

**Experiment:** 3 sizes × 4 quant levels = 12 checkpoints, all scored on the same items:
chrF++ (1,012 sentences per direction), Belebele (900 questions), BPB (488 passages).

**Key part: what we measure**

`BPB = −Σ log₂ p(token) / UTF-8 bytes`

BPB divides by bytes, not tokens, so it is fair across languages. `d` is computed per language,
and the CI comes from a paired bootstrap with 5,000 resamples.

**Result**

- Gujarati degrades more in only 1 of 9 chrF comparisons.
- 1.5B Belebele at int4: English −17%, Gujarati −11%.
- fp8 and int8 are about free. Quality only moves at int4.

**Verdict: MIXED.** Gujarati starts near the 0.25 chance floor, so it has less room to fall.

<sub>Code: `src/quality.py`, `scripts/04_quality_grid.sh`, `scripts/run_chrf.sh` → 12 × `results/raw/quality_*.json`</sub>

#### E5: Calibration language (H5)

**Hypothesis:** English calibration data hurts Gujarati more than Gujarati calibration data.
Pass if: 95% CI of `Δ = acc_gu(calib_gu) − acc_gu(calib_en)` excludes 0

**Experiment:** 7B int4 (GPTQ) calibrated three ways: en / gu / mix, with equal token budgets (~6k tokens),
then scored on Belebele and BPB.

**Key part: what we control**

Calibration sets have equal tokens, not equal sentences. Otherwise Gujarati would get 7× less text.

**Result**

| | calib_gu | calib_en |
|---|---|---|
| Belebele (gu) | 0.554 | 0.520 |
| BPB (gu) | 0.929 | 1.022 |

`Δ = +0.034`, CI [0.004, 0.066]

**Verdict: PASS (weak).** One model, one seed, 6k tokens. The rule said chrF, but we used Belebele
because chrF wasn't run on these checkpoints.

<sub>Code: `src/build_calibration.py`, `src/quantize.py`, `scripts/05_calibration.sh` → `results/raw/quality_ablation_*.json`</sub>

---

## 3. Key findings

### 1. The token tax comes from the tokenizer

![Token inflation per tokenizer](figures/01_token_inflation_belebele_flores.png)

`r = tokens(gu) / tokens(en)`

| Tokenizer | Qwen2.5 (ours) | Sarvam |
|---|---|---|
| median r | **6.88** | **1.22** |

**Why:** Qwen encodes 86% of Gujarati as raw byte pieces, and Sarvam only 3%.

### 2. Gujarati breaks latency and memory, because of token count

![Latency and throughput vs concurrency](figures/03_latency_concurrency.png)
<sub>"gu" = Gujarati output (en→gu), "en" = English output (gu→en). Same source sentences.</sub>

```
latency ratio ≈ token ratio:  6.23 ≈ 6.52   (7B bf16)
KV per request:               34 MB (gu) vs 6 MB (en) = 5.6×
```

| 7B bf16 at c64 | Gujarati | English |
|---|---|---|
| e2e p95 | 48.0 s | 10.8 s |
| throughput | 2.5 req/s | 9.7 req/s |

- Against a 3 s p95 target, Gujarati output already fails at c1 in every config. English first fails at c8–c128.
- Preemption starts at c128 (bf16) and c256 (fp8).
- Control: with equal token counts, the times are 1.017 s vs 1.018 s, so the cost is length, not language.

**Why:** `e2e = TTFT + n_out · TPOT`, so more output tokens means proportionally more time.
Each request also holds more KV cache.

### 3. Quantization doesn't single out Gujarati

![Quality vs quantization level](figures/04_quality_vs_quant.png)
<sub>chrF++ "en" = gu→en, "gu" = en→gu. Belebele and BPB: language of the passage.</sub>

`d = (m_bf16 − m_quant) / m_bf16`

| 1.5B Belebele, int4 | English | Gujarati |
|---|---|---|
| accuracy | 0.814 → 0.674 | 0.373 → 0.333 |
| d | 17% | 11% |

- fp8 and int8 are about free. Quality only moves at int4.
- Size matters more: en→gu chrF is 11 → 16 → 24.5 for 1.5B / 3B / 7B, while bf16 → int4 costs ≤ 1.5 points.
- Gujarati calibration beats English calibration for int4 (Belebele 0.554 vs 0.520).

**Why:** Gujarati starts near the 0.25 chance floor, so it has less room to fall.

### Cause → effect

```
more tokens ──► more KV bytes ──► fewer requests fit
        └─────► more decode steps ──► higher latency
int4 noise ──► small quality drop (not language-specific)
```

---

## 4. Recommendations

1. **Fix the tokenizer first.** An Indic-aware tokenizer (Sarvam: 1.2× instead of 6.9×) would cut Gujarati latency and
   KV use by ~5×. No quantization choice comes close.
2. **Serve 7B with FP8 weights.** It's the cheapest win: quality matches bf16, the KV pool doubles,
   throughput is +43% at c128, and preemption moves from c128 to c256.
3. **Avoid int4 on small models,** and if you use int4, **calibrate with Gujarati or mixed text.**
4. **Don't serve 1.5B/3B for en→gu:** 60%+ of outputs loop or run away.
5. **Budget Gujarati traffic at ~6–7× English cost** per request when sizing capacity.

---

## 5. Demo: one command

All aggregated raw outputs are committed in [`results/raw/`](results/raw/), so the main result rebuilds on a laptop
(CPU only, a few seconds):

```bash
git clone https://github.com/MASUM41/mlse-project.git && cd mlse-project
pip install -r requirements.txt
python src/verdicts.py            # recomputes H1–H5 verdicts + bootstrap CIs from results/raw
```

Optional: `python scripts/analysis_figures.py` redraws figures 03/04 from the same data.

<details>
<summary>Full GPU rerun (WSL2, offline, weights cached, ~1 night)</summary>

```bash
bash scripts/06_smoke.sh qwen2.5-1.5b     # gate: must print ALL GATES PASS
SKIP_14B=1 bash scripts/launch_master.sh  # E2–E5 grid (resumable)
bash scripts/run_chrf.sh                  # chrF pass (needs FLORES access)
python src/verdicts.py && python src/decision_table.py && python src/build_report.py
python scripts/analysis_figures.py
```
Tokenizers only (CPU): `python src/tokenizers_eval.py --data-dir data/processed/belebele_flores --tag belebele_flores`
</details>

---

## 6. Limitations & future work

- **chrF++ not yet checked against human judgement.** A blind rating sheet is ready
  ([`results/tables/rating_sheet.csv`](results/tables/rating_sheet.csv): 40 FLORES sentences × 3 models, labels hidden;
  per-item chrF in [`rating_chrf_scores.csv`](results/tables/rating_chrf_scores.csv)). Next: two Gujarati speakers rate 1–5,
  then report Spearman ρ against sentence chrF.
- **Error bars on figures.** H4/H5 verdicts use paired-bootstrap 95% CIs, but figures 03/04 show point estimates.
  Latency had 1–2 repeats per level, not the planned 3.
- **H2's predicted rule can't fail.** It is the token ratio passed through arithmetic. Measured preemption onset is the real evidence.
- **H3 uses only requests that stopped on their own;** runaways are reported separately (26–62% en→gu).
- **H5 is weak, and its metric changed.** The pre-registered H5 metric was Gujarati chrF, but chrF wasn't run on the
  calibration checkpoints (FLORES access came later), so the verdict uses Gujarati Belebele accuracy instead. This is a deviation from the plan, stated openly.
  Also only ~6k calibration tokens (~2% of the 262k plan), 1 model, 1 seed.
- **One GPU family:** FP8 KV cache isn't supported on sm_89 here (needs nvcc). 14B bf16 doesn't fit 24 GB. No 5090 run.
- Future: Wikipedia-scale calibration, FP8 KV-cache ablation, 14B via quantize-offload, RTX 5090, Indic-tokenizer model.

---

## 7. Q&A backup

<details>
<summary>Why Qwen2.5-Instruct and not the base models?</summary>
Base models never stopped generating (~100% truncation), which makes latency meaningless. Instruct models are also what people actually serve.
</details>

<details>
<summary>Why only one seed / no repeated quality runs?</summary>
Greedy decoding gives the same output every run, so re-running would just repeat it. The variance that matters is
<i>which sentences</i> you test, and that's what the paired bootstrap resamples.
</details>

<details>
<summary>Why BPB instead of perplexity?</summary>
Perplexity is per token, and Gujarati has ~7× more tokens, so the comparison isn't fair. Bits per <i>byte</i> normalises by raw text length, so both languages are on the same scale.
</details>

<details>
<summary>Why does English drop more than Gujarati under int4?</summary>
Floor effect. Gujarati Belebele is already 0.33–0.57 against a 0.25 chance floor, so there's little headroom to lose.
A relative drop on a low baseline is noisy and capped.
</details>

<details>
<summary>What would change the result?</summary>
An Indic tokenizer (removes most of the gap), an FP8 KV cache (doubles KV capacity), a larger model (14B: KV binds much harder), or a looser latency target.
</details>

<details>
<summary>How did you avoid the serving engine being a confound?</summary>
All four quant levels come from one library (llmcompressor) and run on one engine (vLLM 0.34) with identical prompts, decoding and memory budget.
</details>

<details>
<summary>Why is Sarvam the "good tokenizer" and not IndicBERT-v2 (1.19×)?</summary>
IndicBERT-v2 fails the round-trip check on all 488 passages: decoding doesn't give back the original text, so its low count isn't a fair comparison.
XLM-R (105 failures) and mBERT (352) also fail on some passages and are excluded from the verdict. Sarvam is lossless.
OPUS-100 (2,000 sentences) gives the same picture: Qwen 7.0×, Sarvam 1.3×.
</details>

<details>
<summary>Why does Qwen need so many tokens for Gujarati?</summary>
Gujarati script is rare in English-heavy BPE training data, so there are almost no Gujarati sub-words in the vocabulary.
The text falls back to raw UTF-8 bytes (3 bytes per Gujarati character). Byte-fragment share of Gujarati tokens:
Sarvam 3%, XLM-R 2%, mBERT 0%, Qwen 86%, Mistral 85%, GPT-2 93%, Phi-3 95%.
</details>

<details>
<summary>Why does the predicted-concurrency figure (02) show most bars at 256?</summary>

![Predicted concurrency](figures/02_memory_concurrency.png)

vLLM's scheduler cap (`max_num_seqs = 256`) binds before memory does. The KV limit only binds for 7B bf16
(Gujarati 188) and 14B (paper only, not run). So the 0.178 ratio is the KV-only ratio, and measured preemption is the real test.
</details>

<details>
<summary>Where exactly does each config break? (knee table)</summary>

Knee = first concurrency where p95 e2e > 3 s (pre-registered for the 4090) or preemptions > 0.

| Config | English output first fails at | Gujarati output first fails at | e2e p95 @ c64 (gu / en) | throughput @ c64 (gu / en) |
|---|---|---|---|---|
| 1.5B bf16 | c128 | c1 | 15.0 s / 2.8 s | 6.3 / 39.2 req/s |
| 3B bf16 | c64 | c1 | 24.4 s / 5.1 s | 3.4 / 20.0 req/s |
| 7B bf16 | c8 | c1 | 48.0 s / 10.8 s | 2.5 / 9.7 req/s |
| 7B fp8 | c32 | c1 | 36.2 s / 7.7 s | 3.5 / 13.5 req/s |
| 7B int4 | c32 | c1 | 30.4 s / 9.5 s | 4.2 / 11.0 req/s |
</details>

<details>
<summary>What are "runaway" outputs, and why do small models have so many?</summary>
Outputs that hit the token cap instead of stopping, classified as loop / wrong script / cap too small / overlong.
60–62% of en→gu outputs from 1.5B/3B run away (26% for 7B): the small models get stuck repeating a word. Examples in
<a href="results/tables/runaway_examples.md"><code>results/tables/runaway_examples.md</code></a>.
That's why H3 counts only requests that stopped on their own.
</details>

<details>
<summary>What does FP8 buy on 7B?</summary>
FP8 halves the weights (15.2 → 7.6 GB), so the KV pool grows from 6.4 to 14.1 GB. Preemption moves from c128 to c256,
and throughput at c128 goes up 43% (3.3 → 4.7 req/s), with quality matching bf16.
</details>

---

<details>
<summary><b>Appendix A: full quality tables</b></summary>

**chrF++ (en→gu / gu→en)**

| Model | bf16 | fp8 | int8 | int4 |
|---|---|---|---|---|
| 1.5B | 11.1 / 27.4 | 11.4 / 27.0 | 11.1 / 27.2 | 11.3 / 25.1 |
| 3B | 16.3 / 41.0 | 16.6 / 40.9 | 16.4 / 41.3 | 14.8 / 38.6 |
| 7B | 24.5 / 48.1 | 24.6 / 47.8 | 24.5 / 48.0 | 23.3 / 46.8 |

**Belebele accuracy (en / gu, chance 0.25)**

| Model | bf16 | int4 |
|---|---|---|
| 1.5B | 0.814 / 0.373 | 0.674 / 0.333 |
| 3B | 0.898 / 0.494 | 0.864 / 0.464 |
| 7B | 0.914 / 0.573 | 0.907 / 0.552 |

**BPB (en / gu, lower is better)**

| Model | bf16 | int4 |
|---|---|---|
| 1.5B | 0.874 / 0.951 | 0.930 / 1.008 |
| 3B | 0.844 / 0.912 | 0.872 / 0.937 |
| 7B | 0.808 / 0.910 | 0.832 / 0.926 |

**Serving, en→gu**

| Model | e2e p95 @ c1 | runaway rate | throughput @ c128 | preemptions start |
|---|---|---|---|---|
| 1.5B bf16 | 8.7 s | 60% | 8.2 req/s | none (≤ 256) |
| 3B bf16 | 15.7 s | 62% | 4.7 req/s | 256 |
| 7B bf16 | 32.4 s | 26% | 3.3 req/s | 128 |
| 7B fp8 | 22.6 s | 24% | 4.7 req/s | 256 |
| 7B int4 | 12.1 s | 26% | 4.8 req/s | none |

Every number traces to `results/raw/`. Joined view: [`results/tables/decision_table.csv`](results/tables/decision_table.csv).
Narrative log of pivots: [`report/summary.md`](report/summary.md). Auto-generated report: [`report/report.md`](report/report.md).
</details>

<details>
<summary><b>Appendix B: repo structure</b></summary>

```
configs/   thresholds.yaml (frozen H1–H5 rules) · models.yaml · experiments.yaml
src/       tokenizers_eval.py (E1) · memory.py (E2) · serve_bench.py (E3) · quality.py (E4)
           build_calibration.py + quantize.py (E5) · stats.py (paired bootstrap)
           verdicts.py · decision_table.py · build_report.py · analyze_runaway.py · utils.py (manifests, seeds)
scripts/   06_smoke.sh (gate) · launch_master.sh / master_run.sh (overnight driver) · run_chrf.sh
           analysis_figures.py · build_rating_sheet.py · wsl_*.sh (environment setup)
results/   raw/ (12 quality JSONs, 54 serving CSVs, memory, tokenizers, calibration test) · tables/
figures/   01 tokenizers · 02 memory · 03 latency/throughput · 04 quality vs quant
report/    report.md (auto) · summary.md (narrative)
```
</details>

<details>
<summary><b>Appendix C: environment</b></summary>

RTX 4090 24 GB (sm_89) · WSL2 Ubuntu 26.04 · Python 3.12 · torch 2.14+cu130 · vLLM 0.34.0 · llmcompressor 0.15 ·
GCC 16.2 (micromamba, no sudo). CPU-side demo: Python 3.11+, `requirements.txt`.
</details>
