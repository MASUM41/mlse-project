# Gujarati vs English under a 24 GB GPU limit — Final Summary

_Project: `mlse-project` (local: `gujarati-24gb`) · branch `master` · GPU: RTX 4090 (24 GB, sm_89)_

---

## 1. The question we chose

On one GPU with a fixed 24 GB memory budget, as model size shrinks and weights are
quantized harder, **what breaks first for Gujarati: memory, latency, or quality — and
is it different from English?**

We decided at the outset that this would be answered with **pre-registered, falsifiable
hypotheses** (H1–H5) whose pass/fail rules were frozen in `configs/thresholds.yaml`
**before** any experiment ran. A null or negative result was declared a valid finding.

### Hypotheses (frozen before data)
| # | Claim | Pass rule |
|---|---|---|
| H1 | Gujarati costs far more tokens than English (ratio > 2x, big spread) | median ratio > 2.0 AND spread > 0.5 |
| H2 | Gujarati uses proportionally more KV cache; fewer requests fit concurrently | concurrency(gu)/concurrency(en) < 0.9 for >50% of configs |
| H3 | Per-sentence latency is worse for Gujarati by ~the token ratio | observed/token ratio within [0.7, 1.3] |
| H4 | Quantization degrades Gujarati more than English | 95% CI of (drop_gu − drop_en) excludes 0 |
| H5 | English calibration hurts Gujarati more than Gujarati calibration | CI of gap excludes 0 |

---

## 2. What we decided (design)

- **Family:** Qwen2.5-**Instruct** (base models rambled and never terminated; instruct is the realistic serving case). Sizes **1.5B / 3B / 7B** (fits 24 GB at bf16).
- **Quant levels:** bf16, fp8, int8, int4 (GPTQ for int4), one library (llmcompressor → vLLM).
- **Budget:** single RTX 4090, `gpu_memory_utilization = 0.90` (~22 GB), headless (desktop on iGPU).
- **Serving:** vLLM 0.34 in WSL2, greedy decoding (temp 0), chat-template + translator system prompt + repetition penalty (needed to stop small-model rambling).
- **Data:** FLORES-200 (canonical, gated) for chrF; Belebele passages for BPB; Belebele for MCQ accuracy.
- **Everything offline:** all weights/data cached locally; `HF_HUB_OFFLINE=1`.

---

## 3. What we changed along the way (honest log of pivots)

| # | Decision | Why |
|---|---|---|
| 1 | **14B dropped → future work** | bf16 ~29.5 GB exceeds the 24 GB budget; quantization needed ~29.5 GB RAM vs 31 GB WSL cap (risk). |
| 2 | **RTX 5090 → future work** | separate machine, needs its own setup + merge. |
| 3 | **chrF initially skipped, then enabled** | FLORES was gated; after access granted, we downloaded devtest+dev and ran chrF on all 12 cells. |
| 4 | **base → instruct models** | base models produced non-terminating output (≈100% truncation). |
| 5 | **Truncation fixes** | chat template + system prompt + repetition penalty + direction-appropriate caps. |
| 6 | **Fixed a runner bug** | `pkill -f vllm` between cells was killing the run; added a per-cell 25-min timeout after an fp8 generation hang. |
| 7 | **FP8 KV-cache ablation → documented as unsupported** | vLLM fp8-KV fails on sm_89 both backends (flashinfer-native crashes; FLASH_ATTN needs nvcc). |
| 8 | **Calibration stayed small** | OPUS 6k tokens (2% of budget); Wikipedia download deferred. H5 labeled *weak evidence*. |

---

## 4. Which experiments we ran

| Exp | What | Runs |
|---|---|---|
| **E1 Tokenizer inflation** | tokens/sentence gu vs en, 8 tokenizers | 488 FLORES passages × 8 tokenizers (+ 2,000 OPUS-100 sentences) |
| **E2 Memory model** | KV bytes/token → predicted concurrency per (size, quant, lang) | 32 configs |
| **E3 Serving benchmark** | TTFT/TPOT/e2e/throughput, concurrency sweep, natural + length-matched, 2 directions | 54 CSVs (bf16, fp8, int4 × 3 sizes) |
| **E4 Quality grid** | BPB (bits/byte), Belebele accuracy, chrF++ (en↔gu) per (size, quant) | 12 cells |
| **E5 Calibration ablation** | 7B INT4 with en/gu/mix calibration → quality | 3 runs |

---

## 5. What results we got

### E1 — Tokenizer inflation (H1): **PASS**
Gujarati costs **6.9–12.4×** the tokens of English (median **8.69×**), with a huge spread:

| Tokenizer | Median gu/en ratio | Note |
|---|---|---|
| IndicBERT-v2 | 1.19× | fails round-trip on all 488 passages (lossy) → excluded |
| Sarvam (Indic) | **1.22×** | best lossless tokenizer for Gujarati |
| XLM-RoBERTa | 1.42× | |
| **Qwen2.5** (our family) | **6.88×** | the cost we actually pay |
| Mistral | 8.69× | |
| Phi-3 | 10.01× | |
| GPT-2 (byte-level) | **12.36×** | ~93% of gu tokens are byte fragments (Qwen: 86%) |

**Practical takeaway:** an Indic tokenizer nearly erases the gap (1.2× vs 12×).

### E2 — Memory model (H2): **PASS**
Predicted concurrency for Gujarati ≈ **0.178×** English (~5.6× fewer users), identical
across quants (it's token-count-driven, not weight-driven). Confirmed live:
- 7B bf16: preemptions begin at concurrency **128**
- 7B fp8: pushed to **256** (memory pressure relieved)

### E3 — Serving latency (H3): **PASS 9/9**
Per-sentence latency scales with the token ratio across all 9 (size×quant) configs.
Example (7B bf16, en→gu): **32.4 s @ concurrency 1** (Gujarati output), output-token
ratio ≈ latency ratio (ratio-of-ratios ≈ 0.95).

| Model/quant | e2e p95 @ c1 (en→gu) | runaway rate | thr @ c128 | preemptions start |
|---|---|---|---|---|
| 1.5B bf16 | 8.7 s | 60% | 8.2 req/s | none (≤256) |
| 3B bf16 | 15.7 s | 62% | 4.7 req/s | 256 |
| **7B bf16** | **32.4 s** | **26%** | 3.3 req/s | 128 |
| 7B fp8 | 22.6 s | 24% | **4.7 req/s (+43%)** | 256 |
| 7B int4 | 12.1 s | 26% | 4.8 req/s | none |

**Small models ramble badly** (1.5B/3B: 60–62% of en→gu outputs run to the cap);
**7B is far better behaved** (26%). FP8 measurably relieves memory pressure.

### E4 — Quality grid

**BPB (bits per byte, lower = better).** Gujarati always worse; quantization raises both.

| Model | bf16 en / gu | int4 en / gu |
|---|---|---|
| 1.5B | 0.874 / 0.951 | 0.930 / 1.008 |
| 3B | 0.844 / 0.912 | 0.872 / 0.937 |
| 7B | 0.808 / 0.910 | 0.832 / 0.926 |

**Belebele accuracy (chance = 0.25).** Big en↔gu gap; int4 hurts English most.

| Model | bf16 en / gu | int4 en / gu |
|---|---|---|
| 1.5B | 0.814 / 0.373 | 0.674 / 0.333 |
| 3B | 0.898 / 0.494 | 0.864 / 0.464 |
| 7B | 0.914 / 0.573 | 0.907 / 0.552 |

**chrF++ (en→gu / gu→en).** Size dominates; int4 consistently weakest.

| Model | bf16 | fp8 | int8 | int4 |
|---|---|---|---|---|
| 1.5B | 11.1 / 27.4 | 11.4 / 27.0 | 11.1 / 27.2 | 11.3 / 25.1 |
| 3B | 16.3 / 41.0 | 16.6 / 40.9 | 16.4 / 41.3 | 14.8 / 38.6 |
| 7B | 24.5 / 48.1 | 24.6 / 47.8 | 24.5 / 48.0 | 23.3 / 46.8 |

### E5 — Calibration ablation (H5): **PASS (weak)**
7B INT4 calibrated on **Gujarati** vs **English** text:
- Gujarati Belebele: **0.554 (gu-calib) vs 0.520 (en-calib)**, Δ = +0.034, CI [0.004, 0.066]
- Gujarati BPB: **0.929 (gu-calib) vs 1.022 (en-calib)** — gu-calib clearly better
- English metrics barely moved.

**English calibration hurts Gujarati.** Labeled *weak evidence* (single model/seed, ~6k-token calibration ≈ 2% of budget, CI near zero).

---

## 6. Verdicts (H1–H5)

| H | Verdict | One-line answer |
|---|---|---|
| **H1** | ✅ **PASS** | Gujarati costs ~9× the tokens (1.2× on an Indic tokenizer). |
| **H2** | ✅ **PASS** | ~5.6× fewer Gujarati users fit; FP8 KV would help (unsupported here). |
| **H3** | ✅ **PASS** | Per-sentence latency scales with the token ratio (9/9 configs). |
| **H4** | 🟡 **MIXED** | Quantization degrades Gujarati more in only 1/9 chrF comparisons; English often degrades more (Gujarati's low baseline → floor effect). |
| **H5** | ✅ **PASS (weak)** | English calibration hurts Gujarati; calibrate with Gujarati/mixed text. |

### The answer to the original question
**What breaks first for Gujarati is memory and latency — via the token count — not quality.**
Quality under quantization is *not* specifically worse for Gujarati than for English
(H4 is mixed/floor-limited). The dominant, measurable penalty is the **~7–9× token
inflation**, which directly drives ~7× latency and ~5.6× lower concurrency. That penalty
is largely **fixable at the tokenizer level** (Indic tokenizer ≈ 1.2× instead of 7–12×).

---

## 7. What is future work (not run)

- **Human check of chrF++** — blind rating sheet ready (`results/tables/rating_sheet.csv`, 40 sentences × 3 models); rate 1–5 and report Spearman ρ vs sentence chrF.
- **Error bars on figures** — H4/H5 verdicts already use paired-bootstrap CIs; figures 03/04 show point estimates; latency had only 1–2 repeats per level.
- **Larger calibration sets** (Wikipedia, ~262k-token budget) → re-quantize INT4, rerun INT4 + H5.
- **FP8 KV-cache ablation** — needs a CUDA toolkit (nvcc) or newer vLLM; script ready (`scripts/retry_kvfp8.sh`).
- **14B model** — quantize via GPU/CPU split or a second machine (bf16 doesn't fit 24 GB).
- **RTX 5090 second machine** — mirror WSL stack, run larger sizes, merge results (no card-to-card latency comparison).

## 8. System limitations (documented)

- Single RTX 4090, 24 GB, 0.90 utilization (~22 GB).
- WSL RAM cap ~31 GB (limits bf16 load for quantization).
- sm_89 kernel gaps (FP8 KV needs nvcc; flashinfer-native fp8-KV crashes).
- chrF on FLORES paragraphs truncates ~80% en→gu on small models (kept; reported).

---

_All numbers trace to `results/raw/` with manifests in `logs/`. Nothing hand-typed._
