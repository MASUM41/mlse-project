# Gujarati vs English under a 24 GB GPU limit

_Generated 2026-12-01T18:35:21.975098+00:00 from `results/raw/`._

**Thresholds version 1** (frozen before results).

## Environment

- GPU: ['NVIDIA GeForce RTX 4090']
- Python 3.12.16, torch 2.14.0+cu130, transformers 5.21.0, vllm 0.34.0
- git a1bc7d28424fab7b7bcd6df5ba3c0a5c5cf5e4e9

## Hypotheses (pre-registered)

| hypothesis | status |
|---|---|
| H1 | PASS |
| H2 | PASS |
| H3 | PASS |
| H4 | FAIL |
| H5 | PASS |

- **H1** (PASS): `{"corpus": "belebele_flores", "median_of_tokenizer_medians": 8.689, "spread_p95_p5": 10.088, "per_tokenizer_median": {"gpt2-bytelvl": 12.36, "mistral": 8.69, "phi3": 10.01, "qwen2.5": 6.88, "sarvam": 1.22}, "excluded_roundtrip_failures": {"xlm-roberta": 105, "bert-multilingual": 352, "indicbert-v2": 488}}`

- **H2** (PASS): `{"fraction_below_0.9": 1.0, "min_ratio": 0.178, "max_ratio": 0.178, "note": "predicted ratio is identical in every config (it is the measured token ratio passed through arithmetic); the rule cannot fail. Treat measured serving concurrency (Exp 3 knee) as the real test."}`

- **H3** (PASS): `{"passed": "3/3", "per_config": {"qwen2.5-1.5b_bf16": {"observed_latency_ratio": 6.757, "output_token_ratio": 7.115, "ratio_of_ratios": 0.95, "pass": true}, "qwen2.5-3b_bf16": {"observed_latency_ratio": 7.055, "output_token_ratio": 7.418, "ratio_of_ratios": 0.951, "pass": true}, "qwen2.5-7b_bf16": {"observed_latency_ratio": 5.939, "output_token_ratio": 6.222, "ratio_of_ratios": 0.955, "pass": true`

- **H4** (FAIL): `{"headline_metric": "chrf_rel_drop", "supported": "0/9", "n_comparisons": 18}`

- **H5** (PASS): `{"metric": "belebele_gu_accuracy", "calib_gu_minus_calib_en": {"mean": 0.034444444444444444, "ci_low": 0.0044444444444444444, "ci_high": 0.06555555555555556, "n": 900}, "bpb_gu": {"calib_en": 1.0219964056283088, "calib_gu": 0.9286648803026502, "gu_better": true}}`

## Experiment 1 — tokenizer inflation

_corpus: belebele_flores_

| tokenizer | vocab_size | n_sentences | ratio_mean | ratio_median | ratio_p5 | ratio_p95 | byte_fallback_mean | roundtrip_failures |
|---|---|---|---|---|---|---|---|---|
| qwen2.5 | 151643 | 488 | 7.252 | 6.878 | 3.478 | 13.201 | 0.858 | 0 |
| mistral | 32768 | 488 | 9.238 | 8.689 | 4.470 | 16.633 | 0.845 | 0 |
| sarvam | 68096 | 488 | 1.294 | 1.220 | 0.632 | 2.388 | 0.030 | 0 |
| gpt2-bytelvl | 50257 | 488 | 13.054 | 12.362 | 6.214 | 24.056 | 0.928 | 0 |
| xlm-roberta | 250002 | 488 | 1.518 | 1.419 | 0.757 | 2.751 | 0.023 | 105 |
| bert-multilingual | 119547 | 488 | 2.544 | 2.362 | 1.251 | 4.585 | 0.000 | 352 |
| indicbert-v2 | 250000 | 488 | 1.247 | 1.186 | 0.607 | 2.194 | 0.000 | 488 |
| phi3 | 32000 | 488 | 10.650 | 10.006 | 5.023 | 19.033 | 0.953 | 0 |


> **Data-quality flag (sanity 10.2):** these tokenizers fail decode(encode(x))==x on Gujarati and their ratios should be treated as suspect: xlm-roberta (105), bert-multilingual (352), indicbert-v2 (488).

![token inflation](../figures/01_token_inflation_belebele_flores.png)

## Experiment 2 — memory model

| model | quant | lang | weights_gb | kv_pool_gb | max_concurrency |
|---|---|---|---|---|---|
| qwen2.5-1.5b | bf16 | eng_Latn | 3.080 | 18.601 | 256.000 |
| qwen2.5-1.5b | bf16 | guj_Gujr | 3.080 | 18.601 | 256.000 |
| qwen2.5-1.5b | fp8 | eng_Latn | 1.540 | 20.141 | 256.000 |
| qwen2.5-1.5b | fp8 | guj_Gujr | 1.540 | 20.141 | 256.000 |
| qwen2.5-1.5b | int8 | eng_Latn | 1.540 | 20.141 | 256.000 |
| qwen2.5-1.5b | int8 | guj_Gujr | 1.540 | 20.141 | 256.000 |
| qwen2.5-1.5b | int4 | eng_Latn | 0.828 | 20.854 | 256.000 |
| qwen2.5-1.5b | int4 | guj_Gujr | 0.828 | 20.854 | 256.000 |
| qwen2.5-3b | bf16 | eng_Latn | 6.180 | 15.501 | 256.000 |
| qwen2.5-3b | bf16 | guj_Gujr | 6.180 | 15.501 | 256.000 |
| qwen2.5-3b | fp8 | eng_Latn | 3.090 | 18.591 | 256.000 |
| qwen2.5-3b | fp8 | guj_Gujr | 3.090 | 18.591 | 256.000 |
| qwen2.5-3b | int8 | eng_Latn | 3.090 | 18.591 | 256.000 |
| qwen2.5-3b | int8 | guj_Gujr | 3.090 | 18.591 | 256.000 |
| qwen2.5-3b | int4 | eng_Latn | 1.661 | 20.021 | 256.000 |
| qwen2.5-3b | int4 | guj_Gujr | 1.661 | 20.021 | 256.000 |
| qwen2.5-7b | bf16 | eng_Latn | 15.240 | 6.441 | 256.000 |
| qwen2.5-7b | bf16 | guj_Gujr | 15.240 | 6.441 | 188.159 |
| qwen2.5-7b | fp8 | eng_Latn | 7.620 | 14.061 | 256.000 |
| qwen2.5-7b | fp8 | guj_Gujr | 7.620 | 14.061 | 256.000 |
| qwen2.5-7b | int8 | eng_Latn | 7.620 | 14.061 | 256.000 |
| qwen2.5-7b | int8 | guj_Gujr | 7.620 | 14.061 | 256.000 |
| qwen2.5-7b | int4 | eng_Latn | 4.096 | 17.586 | 256.000 |
| qwen2.5-7b | int4 | guj_Gujr | 4.096 | 17.586 | 256.000 |
| qwen2.5-14b | bf16 | eng_Latn | 29.540 | 0.000 | 0.000 |
| qwen2.5-14b | bf16 | guj_Gujr | 29.540 | 0.000 | 0.000 |
| qwen2.5-14b | fp8 | eng_Latn | 14.770 | 6.911 | 256.000 |
| qwen2.5-14b | fp8 | guj_Gujr | 14.770 | 6.911 | 58.884 |
| qwen2.5-14b | int8 | eng_Latn | 14.770 | 6.911 | 256.000 |
| qwen2.5-14b | int8 | guj_Gujr | 14.770 | 6.911 | 58.884 |
| qwen2.5-14b | int4 | eng_Latn | 7.939 | 13.743 | 256.000 |
| qwen2.5-14b | int4 | guj_Gujr | 7.939 | 13.743 | 117.083 |

## Decision table (section 7)

### summary

| section | model | quant | lang | metric | value | pass_fail | quality_ok | latency_ok |
|---|---|---|---|---|---|---|---|---|
| summary | finaltest | finaltest | eng_Latn | serves_language | PENDING | PENDING | nan | nan |
| summary | finaltest | finaltest | guj_Gujr | serves_language | PENDING | PENDING | nan | nan |
| summary | fixtest | fixtest | eng_Latn | serves_language | PENDING | PENDING | nan | nan |
| summary | fixtest | fixtest | guj_Gujr | serves_language | PENDING | PENDING | nan | nan |
| summary | qwen2.5-1.5b | bf16 | eng_Latn | serves_language | SERVES | SERVES | True | True |
| summary | qwen2.5-1.5b | bf16 | guj_Gujr | serves_language | NO | NO | True | False |
| summary | qwen2.5-3b | bf16 | eng_Latn | serves_language | SERVES | SERVES | True | True |
| summary | qwen2.5-3b | bf16 | guj_Gujr | serves_language | NO | NO | True | False |
| summary | qwen2.5-7b | bf16 | eng_Latn | serves_language | NO | NO | True | False |
| summary | qwen2.5-7b | bf16 | guj_Gujr | serves_language | NO | NO | True | False |
| summary | truncfix | truncfix | eng_Latn | serves_language | PENDING | PENDING | nan | nan |
| summary | truncfix | truncfix | guj_Gujr | serves_language | PENDING | PENDING | nan | nan |
| summary | qwen2.5-1.5b | fp8 | eng_Latn | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-1.5b | fp8 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-1.5b | int4 | eng_Latn | serves_language | PENDING | PENDING | False | nan |
| summary | qwen2.5-1.5b | int4 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-1.5b | int8 | eng_Latn | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-1.5b | int8 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-3b | fp8 | eng_Latn | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-3b | fp8 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-3b | int4 | eng_Latn | serves_language | PENDING | PENDING | False | nan |
| summary | qwen2.5-3b | int4 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-3b | int8 | eng_Latn | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-3b | int8 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-7b | fp8 | eng_Latn | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-7b | fp8 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-7b | int4 | eng_Latn | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-7b | int4 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-7b | int8 | eng_Latn | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-7b | int8 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |

### quality

| section | model | quant | lang | metric | value | pass_fail | source | abs_increase | abs_drop |
|---|---|---|---|---|---|---|---|---|---|
| quality | qwen2.5-1.5b | bf16 | eng_Latn | bpb | 0.8737512485784896 | BASELINE | belebele_flores_passages | nan | nan |
| quality | qwen2.5-1.5b | bf16 | guj_Gujr | bpb | 0.9506774587426222 | BASELINE | belebele_flores_passages | nan | nan |
| quality | qwen2.5-1.5b | bf16 | eng_Latn | belebele | 0.8144444444444444 | BASELINE | nan | nan | nan |
| quality | qwen2.5-1.5b | bf16 | guj_Gujr | belebele | 0.37333333333333335 | BASELINE | nan | nan | nan |
| quality | qwen2.5-1.5b | fp8 | eng_Latn | bpb | 0.8752953744196476 | PASS | belebele_flores_passages | 0.002 | nan |
| quality | qwen2.5-1.5b | fp8 | guj_Gujr | bpb | 0.9643840860048537 | PASS | belebele_flores_passages | 0.014 | nan |
| quality | qwen2.5-1.5b | fp8 | eng_Latn | belebele | 0.8022222222222222 | PASS | nan | nan | 0.012 |
| quality | qwen2.5-1.5b | fp8 | guj_Gujr | belebele | 0.36666666666666664 | PASS | nan | nan | 0.007 |
| quality | qwen2.5-1.5b | int4 | eng_Latn | bpb | 0.929596216352262 | FAIL | belebele_flores_passages | 0.056 | nan |
| quality | qwen2.5-1.5b | int4 | guj_Gujr | bpb | 1.008186744531747 | PASS | belebele_flores_passages | 0.058 | nan |
| quality | qwen2.5-1.5b | int4 | eng_Latn | belebele | 0.6744444444444444 | FAIL | nan | nan | 0.140 |
| quality | qwen2.5-1.5b | int4 | guj_Gujr | belebele | 0.3333333333333333 | PASS | nan | nan | 0.040 |
| quality | qwen2.5-1.5b | int8 | eng_Latn | bpb | 0.8747669836026352 | PASS | belebele_flores_passages | 0.001 | nan |
| quality | qwen2.5-1.5b | int8 | guj_Gujr | bpb | 0.9513848711561912 | PASS | belebele_flores_passages | 0.001 | nan |
| quality | qwen2.5-1.5b | int8 | eng_Latn | belebele | 0.8055555555555556 | PASS | nan | nan | 0.009 |
| quality | qwen2.5-1.5b | int8 | guj_Gujr | belebele | 0.37222222222222223 | PASS | nan | nan | 0.001 |
| quality | qwen2.5-3b | bf16 | eng_Latn | bpb | 0.8444457908560039 | BASELINE | belebele_flores_passages | nan | nan |
| quality | qwen2.5-3b | bf16 | guj_Gujr | bpb | 0.9122676240687185 | BASELINE | belebele_flores_passages | nan | nan |
| quality | qwen2.5-3b | bf16 | eng_Latn | belebele | 0.8977777777777778 | BASELINE | nan | nan | nan |
| quality | qwen2.5-3b | bf16 | guj_Gujr | belebele | 0.49444444444444446 | BASELINE | nan | nan | nan |
| quality | qwen2.5-3b | fp8 | eng_Latn | bpb | 0.8428455632897481 | PASS | belebele_flores_passages | -0.002 | nan |
| quality | qwen2.5-3b | fp8 | guj_Gujr | bpb | 0.920830474111182 | PASS | belebele_flores_passages | 0.009 | nan |
| quality | qwen2.5-3b | fp8 | eng_Latn | belebele | 0.8955555555555555 | PASS | nan | nan | 0.002 |
| quality | qwen2.5-3b | fp8 | guj_Gujr | belebele | 0.5155555555555555 | PASS | nan | nan | -0.021 |
| quality | qwen2.5-3b | int4 | eng_Latn | bpb | 0.8720263835808784 | PASS | belebele_flores_passages | 0.028 | nan |
| quality | qwen2.5-3b | int4 | guj_Gujr | bpb | 0.9370440545264498 | PASS | belebele_flores_passages | 0.025 | nan |
| quality | qwen2.5-3b | int4 | eng_Latn | belebele | 0.8644444444444445 | FAIL | nan | nan | 0.033 |
| quality | qwen2.5-3b | int4 | guj_Gujr | belebele | 0.46444444444444444 | PASS | nan | nan | 0.030 |
| quality | qwen2.5-3b | int8 | eng_Latn | bpb | 0.8422028497854985 | PASS | belebele_flores_passages | -0.002 | nan |
| quality | qwen2.5-3b | int8 | guj_Gujr | bpb | 0.9140539429975233 | PASS | belebele_flores_passages | 0.002 | nan |
| quality | qwen2.5-3b | int8 | eng_Latn | belebele | 0.8988888888888888 | PASS | nan | nan | -0.001 |
| quality | qwen2.5-3b | int8 | guj_Gujr | belebele | 0.4911111111111111 | PASS | nan | nan | 0.003 |
| quality | qwen2.5-7b | bf16 | eng_Latn | bpb | 0.8076939847419866 | BASELINE | belebele_flores_passages | nan | nan |
| quality | qwen2.5-7b | bf16 | guj_Gujr | bpb | 0.9100209350159959 | BASELINE | belebele_flores_passages | nan | nan |
| quality | qwen2.5-7b | bf16 | eng_Latn | belebele | 0.9144444444444444 | BASELINE | nan | nan | nan |
| quality | qwen2.5-7b | bf16 | guj_Gujr | belebele | 0.5733333333333334 | BASELINE | nan | nan | nan |
| quality | qwen2.5-7b | fp8 | eng_Latn | bpb | 0.811792551044509 | PASS | belebele_flores_passages | 0.004 | nan |
| quality | qwen2.5-7b | fp8 | guj_Gujr | bpb | 0.9163621754676547 | PASS | belebele_flores_passages | 0.006 | nan |
| quality | qwen2.5-7b | fp8 | eng_Latn | belebele | 0.9111111111111111 | PASS | nan | nan | 0.003 |
| quality | qwen2.5-7b | fp8 | guj_Gujr | belebele | 0.5588888888888889 | PASS | nan | nan | 0.014 |
| quality | qwen2.5-7b | int4 | eng_Latn | bpb | 0.8324015157363703 | PASS | belebele_flores_passages | 0.025 | nan |
| quality | qwen2.5-7b | int4 | guj_Gujr | bpb | 0.9262151943624939 | PASS | belebele_flores_passages | 0.016 | nan |
| quality | qwen2.5-7b | int4 | eng_Latn | belebele | 0.9066666666666666 | PASS | nan | nan | 0.008 |
| quality | qwen2.5-7b | int4 | guj_Gujr | belebele | 0.5522222222222222 | PASS | nan | nan | 0.021 |
| quality | qwen2.5-7b | int8 | eng_Latn | bpb | 0.8073571316060145 | PASS | belebele_flores_passages | -0.000 | nan |
| quality | qwen2.5-7b | int8 | guj_Gujr | bpb | 0.9115242692640563 | PASS | belebele_flores_passages | 0.002 | nan |
| quality | qwen2.5-7b | int8 | eng_Latn | belebele | 0.9133333333333333 | PASS | nan | nan | 0.001 |
| quality | qwen2.5-7b | int8 | guj_Gujr | belebele | 0.5711111111111111 | PASS | nan | nan | 0.002 |

### serving

| section | model | quant | lang | metric | value | pass_fail | gpu | latency_reportable | throughput_req_per_s |
|---|---|---|---|---|---|---|---|---|---|
| serving | finaltest | finaltest | guj_Gujr | knee_concurrency | nan | nan | rtx_4090 | True | nan |
| serving | fixtest | fixtest | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | bf16 | guj_Gujr | knee_concurrency | 8 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | bf16 | guj_Gujr | e2e_p95_at_64 | 3.9446036609999737 | INVALID_TRUNCATION | rtx_4090 | True | 12.662 |
| serving | qwen2.5-1.5b | bf16 | eng_Latn | knee_concurrency | nan | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | bf16 | eng_Latn | e2e_p95_at_64 | 1.4580751659999578 | PASS | rtx_4090 | True | 33.134 |
| serving | qwen2.5-3b | bf16 | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | bf16 | guj_Gujr | e2e_p95_at_64 | 7.08018972900004 | INVALID_TRUNCATION | rtx_4090 | True | 7.059 |
| serving | qwen2.5-3b | bf16 | eng_Latn | knee_concurrency | nan | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | bf16 | eng_Latn | e2e_p95_at_64 | 2.9023211525001216 | PASS | rtx_4090 | True | 16.368 |
| serving | qwen2.5-7b | bf16 | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | bf16 | guj_Gujr | e2e_p95_at_64 | 14.075886776000061 | INVALID_TRUNCATION | rtx_4090 | True | 3.551 |
| serving | qwen2.5-7b | bf16 | eng_Latn | knee_concurrency | 8 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | bf16 | eng_Latn | e2e_p95_at_64 | 6.123424678500214 | FAIL | rtx_4090 | True | 7.627 |
| serving | truncfix | truncfix | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |

### memory

| section | model | quant | lang | metric | value | pass_fail | weights_gb | kv_pool_gb | binding | machine |
|---|---|---|---|---|---|---|---|---|---|---|
| memory | qwen2.5-1.5b | bf16 | eng_Latn | max_concurrency | 256.0 | PASS | 3.080 | 18.601 | scheduler | A |
| memory | qwen2.5-1.5b | bf16 | guj_Gujr | max_concurrency | 256.0 | PASS | 3.080 | 18.601 | scheduler | A |
| memory | qwen2.5-1.5b | fp8 | eng_Latn | max_concurrency | 256.0 | PASS | 1.540 | 20.141 | scheduler | A |
| memory | qwen2.5-1.5b | fp8 | guj_Gujr | max_concurrency | 256.0 | PASS | 1.540 | 20.141 | scheduler | A |
| memory | qwen2.5-1.5b | int8 | eng_Latn | max_concurrency | 256.0 | PASS | 1.540 | 20.141 | scheduler | A |
| memory | qwen2.5-1.5b | int8 | guj_Gujr | max_concurrency | 256.0 | PASS | 1.540 | 20.141 | scheduler | A |
| memory | qwen2.5-1.5b | int4 | eng_Latn | max_concurrency | 256.0 | PASS | 0.828 | 20.854 | scheduler | A |
| memory | qwen2.5-1.5b | int4 | guj_Gujr | max_concurrency | 256.0 | PASS | 0.828 | 20.854 | scheduler | A |
| memory | qwen2.5-3b | bf16 | eng_Latn | max_concurrency | 256.0 | PASS | 6.180 | 15.501 | scheduler | A |
| memory | qwen2.5-3b | bf16 | guj_Gujr | max_concurrency | 256.0 | PASS | 6.180 | 15.501 | scheduler | A |
| memory | qwen2.5-3b | fp8 | eng_Latn | max_concurrency | 256.0 | PASS | 3.090 | 18.591 | scheduler | A |
| memory | qwen2.5-3b | fp8 | guj_Gujr | max_concurrency | 256.0 | PASS | 3.090 | 18.591 | scheduler | A |
| memory | qwen2.5-3b | int8 | eng_Latn | max_concurrency | 256.0 | PASS | 3.090 | 18.591 | scheduler | A |
| memory | qwen2.5-3b | int8 | guj_Gujr | max_concurrency | 256.0 | PASS | 3.090 | 18.591 | scheduler | A |
| memory | qwen2.5-3b | int4 | eng_Latn | max_concurrency | 256.0 | PASS | 1.661 | 20.021 | scheduler | A |
| memory | qwen2.5-3b | int4 | guj_Gujr | max_concurrency | 256.0 | PASS | 1.661 | 20.021 | scheduler | A |
| memory | qwen2.5-7b | bf16 | eng_Latn | max_concurrency | 256.0 | PASS | 15.240 | 6.441 | scheduler | A |
| memory | qwen2.5-7b | bf16 | guj_Gujr | max_concurrency | 188.1588343503231 | PASS | 15.240 | 6.441 | kv | A |
| memory | qwen2.5-7b | fp8 | eng_Latn | max_concurrency | 256.0 | PASS | 7.620 | 14.061 | scheduler | A |
| memory | qwen2.5-7b | fp8 | guj_Gujr | max_concurrency | 256.0 | PASS | 7.620 | 14.061 | scheduler | A |
| memory | qwen2.5-7b | int8 | eng_Latn | max_concurrency | 256.0 | PASS | 7.620 | 14.061 | scheduler | A |
| memory | qwen2.5-7b | int8 | guj_Gujr | max_concurrency | 256.0 | PASS | 7.620 | 14.061 | scheduler | A |
| memory | qwen2.5-7b | int4 | eng_Latn | max_concurrency | 256.0 | PASS | 4.096 | 17.586 | scheduler | A |
| memory | qwen2.5-7b | int4 | guj_Gujr | max_concurrency | 256.0 | PASS | 4.096 | 17.586 | scheduler | A |
| memory | qwen2.5-14b | bf16 | eng_Latn | max_concurrency | 0.0 | DOES_NOT_FIT | 29.540 | 0.000 | weights | A |
| memory | qwen2.5-14b | bf16 | guj_Gujr | max_concurrency | 0.0 | DOES_NOT_FIT | 29.540 | 0.000 | weights | A |
| memory | qwen2.5-14b | fp8 | eng_Latn | max_concurrency | 256.0 | PASS | 14.770 | 6.911 | scheduler | A |
| memory | qwen2.5-14b | fp8 | guj_Gujr | max_concurrency | 58.88392068851202 | PASS | 14.770 | 6.911 | kv | A |
| memory | qwen2.5-14b | int8 | eng_Latn | max_concurrency | 256.0 | PASS | 14.770 | 6.911 | scheduler | A |
| memory | qwen2.5-14b | int8 | guj_Gujr | max_concurrency | 58.88392068851202 | PASS | 14.770 | 6.911 | kv | A |
| memory | qwen2.5-14b | int4 | eng_Latn | max_concurrency | 256.0 | PASS | 7.939 | 13.743 | scheduler | A |
| memory | qwen2.5-14b | int4 | guj_Gujr | max_concurrency | 117.0830806184787 | PASS | 7.939 | 13.743 | kv | A |

### tokenizer

| section | model | quant | lang | metric | value | pass_fail |
|---|---|---|---|---|---|---|
| tokenizer | bert-multilingual | - | guj_Gujr | inflation_ratio_median | 2.362324929971989 | FAIL |
| tokenizer | gpt2-bytelvl | - | guj_Gujr | inflation_ratio_median | 12.361706751666183 | FAIL |
| tokenizer | indicbert-v2 | - | guj_Gujr | inflation_ratio_median | 1.1861900985612326 | PASS |
| tokenizer | mistral | - | guj_Gujr | inflation_ratio_median | 8.6893429225237 | FAIL |
| tokenizer | phi3 | - | guj_Gujr | inflation_ratio_median | 10.005952380952381 | FAIL |
| tokenizer | qwen2.5 | - | guj_Gujr | inflation_ratio_median | 6.877713874910137 | FAIL |
| tokenizer | sarvam | - | guj_Gujr | inflation_ratio_median | 1.2201426024955437 | PASS |
| tokenizer | xlm-roberta | - | guj_Gujr | inflation_ratio_median | 1.4190925353716053 | PASS |
