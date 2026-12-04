# Gujarati vs English under a 24 GB GPU limit

_Generated 2026-12-02T22:42:51.954103+00:00 from `results/raw/`._

**Thresholds version 2** (frozen before results).

## Environment

- GPU: ['NVIDIA GeForce RTX 4090']
- Python 3.12.16, torch 2.14.0+cu130, transformers 5.21.0, vllm 0.34.0
- git bf6fbbbcad561d5e7fece21c01155d493b297a15

## Hypotheses (pre-registered)

| hypothesis | status |
|---|---|
| H1 | PASS |
| H2 | PASS |
| H3 | PASS |
| H4 | MIXED |
| H5 | PASS |

- **H1** (PASS): `{"corpus": "belebele_flores", "median_of_tokenizer_medians": 8.689, "spread_p95_p5": 10.088, "per_tokenizer_median": {"gpt2-bytelvl": 12.36, "mistral": 8.69, "phi3": 10.01, "qwen2.5": 6.88, "sarvam": 1.22}, "excluded_roundtrip_failures": {"xlm-roberta": 105, "bert-multilingual": 352, "indicbert-v2": 488}}`

- **H2** (PASS): `{"fraction_below_0.9": 1.0, "min_ratio": 0.178, "max_ratio": 0.178, "note": "predicted ratio is identical in every config (it is the measured token ratio passed through arithmetic); the rule cannot fail. Treat measured serving concurrency (Exp 3 knee) as the real test."}`

- **H3** (PASS): `{"passed": "9/9", "basis": "stopped requests only", "per_config": {"qwen2.5-1.5b_bf16": {"observed_latency_ratio": 5.042, "output_token_ratio": 5.304, "ratio_of_ratios": 0.951, "pass": true, "runaway_rate_en_gu": 0.6, "runaway_rate_gu_en": 0.0, "n_stopped_en_gu": 40, "n_stopped_gu_en": 100}, "qwen2.5-1.5b_fp8": {"observed_latency_ratio": 5.83, "output_token_ratio": 6.194, "ratio_of_ratios": 0.941,`

- **H4** (MIXED): `{"headline_metric": "chrf_rel_drop", "supported": "1/9", "n_comparisons": 27, "floor_comparisons": 0, "note": "Mixed: quantization degrades Gujarati more than English in only 1 of 9 chrF comparisons; the effect is small and not consistent across sizes/quants. Gujarati's lower baseline leaves less room to fall."}`

- **H5** (PASS): `{"metric": "belebele_gu_accuracy", "strength": "weak: single model (7B), single seed, calibration sets are ~6k tokens (~2% of the usual budget), and the CI is near zero", "calib_gu_minus_calib_en": {"mean": 0.034444444444444444, "ci_low": 0.0044444444444444444, "ci_high": 0.06555555555555556, "n": 900}, "bpb_gu": {"calib_en": 1.0219964056283088, "calib_gu": 0.9286648803026502, "gu_better": true}}`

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
| summary | qwen2.5-1.5b | bf16 | eng_Latn | serves_language | NO | NO | True | False |
| summary | qwen2.5-1.5b | bf16 | guj_Gujr | serves_language | NO | NO | True | False |
| summary | qwen2.5-1.5b | fp8 | eng_Latn | serves_language | NO | NO | True | False |
| summary | qwen2.5-1.5b | fp8 | guj_Gujr | serves_language | NO | NO | True | False |
| summary | qwen2.5-1.5b | int4 | eng_Latn | serves_language | NO | NO | False | False |
| summary | qwen2.5-1.5b | int4 | guj_Gujr | serves_language | NO | NO | True | False |
| summary | qwen2.5-3b | bf16 | eng_Latn | serves_language | NO | NO | True | False |
| summary | qwen2.5-3b | bf16 | guj_Gujr | serves_language | NO | NO | True | False |
| summary | qwen2.5-3b | fp8 | eng_Latn | serves_language | NO | NO | True | False |
| summary | qwen2.5-3b | fp8 | guj_Gujr | serves_language | NO | NO | True | False |
| summary | qwen2.5-3b | int4 | eng_Latn | serves_language | NO | NO | False | False |
| summary | qwen2.5-3b | int4 | guj_Gujr | serves_language | NO | NO | False | False |
| summary | qwen2.5-7b | bf16 | eng_Latn | serves_language | NO | NO | True | False |
| summary | qwen2.5-7b | bf16 | guj_Gujr | serves_language | NO | NO | True | False |
| summary | qwen2.5-7b | fp8 | eng_Latn | serves_language | NO | NO | True | False |
| summary | qwen2.5-7b | fp8 | guj_Gujr | serves_language | NO | NO | True | False |
| summary | qwen2.5-7b | int4 | eng_Latn | serves_language | NO | NO | True | False |
| summary | qwen2.5-7b | int4 | guj_Gujr | serves_language | NO | NO | True | False |
| summary | qwen2.5-1.5b | int8 | eng_Latn | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-1.5b | int8 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-3b | int8 | eng_Latn | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-3b | int8 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-7b | int8 | eng_Latn | serves_language | PENDING | PENDING | True | nan |
| summary | qwen2.5-7b | int8 | guj_Gujr | serves_language | PENDING | PENDING | True | nan |

### quality

| section | model | quant | lang | metric | value | pass_fail | wrong_script_rate | truncation_rate | source | abs_drop | rel_drop | abs_increase |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| quality | qwen2.5-1.5b | bf16 | guj_Gujr | chrf | 11.052255772673034 | BASELINE | 0.000 | 0.843 | nan | nan | nan | nan |
| quality | qwen2.5-1.5b | bf16 | eng_Latn | chrf | 27.42482804046601 | BASELINE | 0.000 | 0.021 | nan | nan | nan | nan |
| quality | qwen2.5-1.5b | bf16 | eng_Latn | bpb | 0.8737512485784896 | BASELINE | nan | nan | belebele_flores_passages | nan | nan | nan |
| quality | qwen2.5-1.5b | bf16 | guj_Gujr | bpb | 0.9506774587426222 | BASELINE | nan | nan | belebele_flores_passages | nan | nan | nan |
| quality | qwen2.5-1.5b | bf16 | eng_Latn | belebele | 0.8144444444444444 | BASELINE | nan | nan | nan | nan | nan | nan |
| quality | qwen2.5-1.5b | bf16 | guj_Gujr | belebele | 0.37333333333333335 | BASELINE | nan | nan | nan | nan | nan | nan |
| quality | qwen2.5-1.5b | fp8 | guj_Gujr | chrf | 11.390884516026764 | PASS | 0.000 | 0.805 | nan | -0.339 | -0.031 | nan |
| quality | qwen2.5-1.5b | fp8 | eng_Latn | chrf | 26.99736436650037 | PASS | 0.000 | 0.033 | nan | 0.427 | 0.016 | nan |
| quality | qwen2.5-1.5b | fp8 | eng_Latn | bpb | 0.8752953744196476 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.002 |
| quality | qwen2.5-1.5b | fp8 | guj_Gujr | bpb | 0.9643840860048537 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.014 |
| quality | qwen2.5-1.5b | fp8 | eng_Latn | belebele | 0.8022222222222222 | PASS | nan | nan | nan | 0.012 | nan | nan |
| quality | qwen2.5-1.5b | fp8 | guj_Gujr | belebele | 0.36666666666666664 | PASS | nan | nan | nan | 0.007 | nan | nan |
| quality | qwen2.5-1.5b | int4 | guj_Gujr | chrf | 11.329595433684588 | PASS | 0.000 | 0.703 | nan | -0.277 | -0.025 | nan |
| quality | qwen2.5-1.5b | int4 | eng_Latn | chrf | 25.12983808204728 | FAIL | 0.000 | 0.059 | nan | 2.295 | 0.084 | nan |
| quality | qwen2.5-1.5b | int4 | eng_Latn | bpb | 0.929596216352262 | FAIL | nan | nan | belebele_flores_passages | nan | nan | 0.056 |
| quality | qwen2.5-1.5b | int4 | guj_Gujr | bpb | 1.008186744531747 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.058 |
| quality | qwen2.5-1.5b | int4 | eng_Latn | belebele | 0.6744444444444444 | FAIL | nan | nan | nan | 0.140 | nan | nan |
| quality | qwen2.5-1.5b | int4 | guj_Gujr | belebele | 0.3333333333333333 | PASS | nan | nan | nan | 0.040 | nan | nan |
| quality | qwen2.5-1.5b | int8 | guj_Gujr | chrf | 11.08162013276576 | PASS | 0.000 | 0.817 | nan | -0.029 | -0.003 | nan |
| quality | qwen2.5-1.5b | int8 | eng_Latn | chrf | 27.228450854843047 | PASS | 0.000 | 0.023 | nan | 0.196 | 0.007 | nan |
| quality | qwen2.5-1.5b | int8 | eng_Latn | bpb | 0.8747669836026352 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.001 |
| quality | qwen2.5-1.5b | int8 | guj_Gujr | bpb | 0.9513848711561912 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.001 |
| quality | qwen2.5-1.5b | int8 | eng_Latn | belebele | 0.8055555555555556 | PASS | nan | nan | nan | 0.009 | nan | nan |
| quality | qwen2.5-1.5b | int8 | guj_Gujr | belebele | 0.37222222222222223 | PASS | nan | nan | nan | 0.001 | nan | nan |
| quality | qwen2.5-3b | bf16 | guj_Gujr | chrf | 16.320608232920357 | BASELINE | 0.003 | 0.625 | nan | nan | nan | nan |
| quality | qwen2.5-3b | bf16 | eng_Latn | chrf | 41.04900792204121 | BASELINE | 0.000 | 0.001 | nan | nan | nan | nan |
| quality | qwen2.5-3b | bf16 | eng_Latn | bpb | 0.8444457908560039 | BASELINE | nan | nan | belebele_flores_passages | nan | nan | nan |
| quality | qwen2.5-3b | bf16 | guj_Gujr | bpb | 0.9122676240687185 | BASELINE | nan | nan | belebele_flores_passages | nan | nan | nan |
| quality | qwen2.5-3b | bf16 | eng_Latn | belebele | 0.8977777777777778 | BASELINE | nan | nan | nan | nan | nan | nan |
| quality | qwen2.5-3b | bf16 | guj_Gujr | belebele | 0.49444444444444446 | BASELINE | nan | nan | nan | nan | nan | nan |
| quality | qwen2.5-3b | fp8 | guj_Gujr | chrf | 16.608641600315437 | PASS | 0.000 | 0.624 | nan | -0.288 | -0.018 | nan |
| quality | qwen2.5-3b | fp8 | eng_Latn | chrf | 40.942745118827936 | PASS | 0.000 | 0.000 | nan | 0.106 | 0.003 | nan |
| quality | qwen2.5-3b | fp8 | eng_Latn | bpb | 0.8428455632897481 | PASS | nan | nan | belebele_flores_passages | nan | nan | -0.002 |
| quality | qwen2.5-3b | fp8 | guj_Gujr | bpb | 0.920830474111182 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.009 |
| quality | qwen2.5-3b | fp8 | eng_Latn | belebele | 0.8955555555555555 | PASS | nan | nan | nan | 0.002 | nan | nan |
| quality | qwen2.5-3b | fp8 | guj_Gujr | belebele | 0.5155555555555555 | PASS | nan | nan | nan | -0.021 | nan | nan |
| quality | qwen2.5-3b | int4 | guj_Gujr | chrf | 14.798557372308126 | FAIL | 0.000 | 0.706 | nan | 1.522 | 0.093 | nan |
| quality | qwen2.5-3b | int4 | eng_Latn | chrf | 38.566868006420584 | FAIL | 0.001 | 0.014 | nan | 2.482 | 0.060 | nan |
| quality | qwen2.5-3b | int4 | eng_Latn | bpb | 0.8720263835808784 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.028 |
| quality | qwen2.5-3b | int4 | guj_Gujr | bpb | 0.9370440545264498 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.025 |
| quality | qwen2.5-3b | int4 | eng_Latn | belebele | 0.8644444444444445 | FAIL | nan | nan | nan | 0.033 | nan | nan |
| quality | qwen2.5-3b | int4 | guj_Gujr | belebele | 0.46444444444444444 | PASS | nan | nan | nan | 0.030 | nan | nan |
| quality | qwen2.5-3b | int8 | guj_Gujr | chrf | 16.412638243593122 | PASS | 0.002 | 0.604 | nan | -0.092 | -0.006 | nan |
| quality | qwen2.5-3b | int8 | eng_Latn | chrf | 41.34040511082089 | PASS | 0.000 | 0.001 | nan | -0.291 | -0.007 | nan |
| quality | qwen2.5-3b | int8 | eng_Latn | bpb | 0.8422028497854985 | PASS | nan | nan | belebele_flores_passages | nan | nan | -0.002 |
| quality | qwen2.5-3b | int8 | guj_Gujr | bpb | 0.9140539429975233 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.002 |
| quality | qwen2.5-3b | int8 | eng_Latn | belebele | 0.8988888888888888 | PASS | nan | nan | nan | -0.001 | nan | nan |
| quality | qwen2.5-3b | int8 | guj_Gujr | belebele | 0.4911111111111111 | PASS | nan | nan | nan | 0.003 | nan | nan |
| quality | qwen2.5-7b | bf16 | guj_Gujr | chrf | 24.51735167266841 | BASELINE | 0.001 | 0.208 | nan | nan | nan | nan |
| quality | qwen2.5-7b | bf16 | eng_Latn | chrf | 48.083111043969346 | BASELINE | 0.001 | 0.000 | nan | nan | nan | nan |
| quality | qwen2.5-7b | bf16 | eng_Latn | bpb | 0.8076939847419866 | BASELINE | nan | nan | belebele_flores_passages | nan | nan | nan |
| quality | qwen2.5-7b | bf16 | guj_Gujr | bpb | 0.9100209350159959 | BASELINE | nan | nan | belebele_flores_passages | nan | nan | nan |
| quality | qwen2.5-7b | bf16 | eng_Latn | belebele | 0.9144444444444444 | BASELINE | nan | nan | nan | nan | nan | nan |
| quality | qwen2.5-7b | bf16 | guj_Gujr | belebele | 0.5733333333333334 | BASELINE | nan | nan | nan | nan | nan | nan |
| quality | qwen2.5-7b | fp8 | guj_Gujr | chrf | 24.56925792810792 | PASS | 0.001 | 0.198 | nan | -0.052 | -0.002 | nan |
| quality | qwen2.5-7b | fp8 | eng_Latn | chrf | 47.78586716645303 | PASS | 0.000 | 0.000 | nan | 0.297 | 0.006 | nan |
| quality | qwen2.5-7b | fp8 | eng_Latn | bpb | 0.811792551044509 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.004 |
| quality | qwen2.5-7b | fp8 | guj_Gujr | bpb | 0.9163621754676547 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.006 |
| quality | qwen2.5-7b | fp8 | eng_Latn | belebele | 0.9111111111111111 | PASS | nan | nan | nan | 0.003 | nan | nan |
| quality | qwen2.5-7b | fp8 | guj_Gujr | belebele | 0.5588888888888889 | PASS | nan | nan | nan | 0.014 | nan | nan |
| quality | qwen2.5-7b | int4 | guj_Gujr | chrf | 23.349754925641165 | PASS | 0.000 | 0.220 | nan | 1.168 | 0.048 | nan |
| quality | qwen2.5-7b | int4 | eng_Latn | chrf | 46.80232391671872 | PASS | 0.000 | 0.001 | nan | 1.281 | 0.027 | nan |
| quality | qwen2.5-7b | int4 | eng_Latn | bpb | 0.8324015157363703 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.025 |
| quality | qwen2.5-7b | int4 | guj_Gujr | bpb | 0.9262151943624939 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.016 |
| quality | qwen2.5-7b | int4 | eng_Latn | belebele | 0.9066666666666666 | PASS | nan | nan | nan | 0.008 | nan | nan |
| quality | qwen2.5-7b | int4 | guj_Gujr | belebele | 0.5522222222222222 | PASS | nan | nan | nan | 0.021 | nan | nan |
| quality | qwen2.5-7b | int8 | guj_Gujr | chrf | 24.507502277087244 | PASS | 0.002 | 0.210 | nan | 0.010 | 0.000 | nan |
| quality | qwen2.5-7b | int8 | eng_Latn | chrf | 48.031251028612935 | PASS | 0.000 | 0.000 | nan | 0.052 | 0.001 | nan |
| quality | qwen2.5-7b | int8 | eng_Latn | bpb | 0.8073571316060145 | PASS | nan | nan | belebele_flores_passages | nan | nan | -0.000 |
| quality | qwen2.5-7b | int8 | guj_Gujr | bpb | 0.9115242692640563 | PASS | nan | nan | belebele_flores_passages | nan | nan | 0.002 |
| quality | qwen2.5-7b | int8 | eng_Latn | belebele | 0.9133333333333333 | PASS | nan | nan | nan | 0.001 | nan | nan |
| quality | qwen2.5-7b | int8 | guj_Gujr | belebele | 0.5711111111111111 | PASS | nan | nan | nan | 0.002 | nan | nan |

### serving

| section | model | quant | lang | metric | value | pass_fail | gpu | latency_reportable | throughput_req_per_s |
|---|---|---|---|---|---|---|---|---|---|
| serving | qwen2.5-1.5b | bf16 | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | bf16 | guj_Gujr | e2e_p95_at_64 | 15.041255013999944 | FAIL | rtx_4090 | True | 6.276 |
| serving | qwen2.5-1.5b | bf16 | guj_Gujr | runaway_rate_at_64 | 0.53515625 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | bf16 | guj_Gujr | e2e_p95_stopped_at_64 | 5.897390997000002 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | bf16 | eng_Latn | knee_concurrency | 128 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | bf16 | eng_Latn | e2e_p95_at_64 | 2.784049791999905 | PASS | rtx_4090 | True | 39.172 |
| serving | qwen2.5-1.5b | bf16 | eng_Latn | runaway_rate_at_64 | 0.0 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | bf16 | eng_Latn | e2e_p95_stopped_at_64 | 2.784049791999905 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | fp8 | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | fp8 | guj_Gujr | e2e_p95_at_64 | 15.538973065999926 | FAIL | rtx_4090 | True | 6.559 |
| serving | qwen2.5-1.5b | fp8 | guj_Gujr | runaway_rate_at_64 | 0.48046875 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | fp8 | guj_Gujr | e2e_p95_stopped_at_64 | 5.72004164900045 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | fp8 | eng_Latn | knee_concurrency | 128 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | fp8 | eng_Latn | e2e_p95_at_64 | 2.50735586600058 | PASS | rtx_4090 | True | 43.129 |
| serving | qwen2.5-1.5b | fp8 | eng_Latn | runaway_rate_at_64 | 0.001953125 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | fp8 | eng_Latn | e2e_p95_stopped_at_64 | 2.505939823000517 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | int4 | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | int4 | guj_Gujr | e2e_p95_at_64 | 12.887900559999252 | FAIL | rtx_4090 | True | 5.353 |
| serving | qwen2.5-1.5b | int4 | guj_Gujr | runaway_rate_at_64 | 0.88671875 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | int4 | guj_Gujr | e2e_p95_stopped_at_64 | 4.612274869999965 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | int4 | eng_Latn | knee_concurrency | 64 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | int4 | eng_Latn | e2e_p95_at_64 | 3.784321459000239 | FAIL | rtx_4090 | True | 33.400 |
| serving | qwen2.5-1.5b | int4 | eng_Latn | runaway_rate_at_64 | 0.3203125 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-1.5b | int4 | eng_Latn | e2e_p95_stopped_at_64 | 2.468007438999848 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | bf16 | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | bf16 | guj_Gujr | e2e_p95_at_64 | 24.400155885999993 | FAIL | rtx_4090 | True | 3.389 |
| serving | qwen2.5-3b | bf16 | guj_Gujr | runaway_rate_at_64 | 0.61328125 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | bf16 | guj_Gujr | e2e_p95_stopped_at_64 | 14.982415473999936 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | bf16 | eng_Latn | knee_concurrency | 64 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | bf16 | eng_Latn | e2e_p95_at_64 | 5.133253115999651 | FAIL | rtx_4090 | True | 20.003 |
| serving | qwen2.5-3b | bf16 | eng_Latn | runaway_rate_at_64 | 0.0 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | bf16 | eng_Latn | e2e_p95_stopped_at_64 | 5.133253115999651 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | fp8 | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | fp8 | guj_Gujr | e2e_p95_at_64 | 22.674424526000166 | FAIL | rtx_4090 | True | 3.631 |
| serving | qwen2.5-3b | fp8 | guj_Gujr | runaway_rate_at_64 | 0.642578125 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | fp8 | guj_Gujr | e2e_p95_stopped_at_64 | 12.565265083999748 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | fp8 | eng_Latn | knee_concurrency | 64 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | fp8 | eng_Latn | e2e_p95_at_64 | 4.17578801000036 | FAIL | rtx_4090 | True | 24.007 |
| serving | qwen2.5-3b | fp8 | eng_Latn | runaway_rate_at_64 | 0.001953125 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | fp8 | eng_Latn | e2e_p95_stopped_at_64 | 4.17578801000036 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | int4 | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | int4 | guj_Gujr | e2e_p95_at_64 | 18.58883477100062 | FAIL | rtx_4090 | True | 4.739 |
| serving | qwen2.5-3b | int4 | guj_Gujr | runaway_rate_at_64 | 0.578125 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | int4 | guj_Gujr | e2e_p95_stopped_at_64 | 10.309337505000258 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | int4 | eng_Latn | knee_concurrency | 64 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | int4 | eng_Latn | e2e_p95_at_64 | 4.9094166419999965 | FAIL | rtx_4090 | True | 21.894 |
| serving | qwen2.5-3b | int4 | eng_Latn | runaway_rate_at_64 | 0.001953125 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-3b | int4 | eng_Latn | e2e_p95_stopped_at_64 | 4.895560197000123 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | bf16 | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | bf16 | guj_Gujr | e2e_p95_at_64 | 47.98381710400008 | FAIL | rtx_4090 | True | 2.525 |
| serving | qwen2.5-7b | bf16 | guj_Gujr | runaway_rate_at_64 | 0.25 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | bf16 | guj_Gujr | e2e_p95_stopped_at_64 | 24.46487930100011 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | bf16 | eng_Latn | knee_concurrency | 8 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | bf16 | eng_Latn | e2e_p95_at_64 | 10.762411583000357 | FAIL | rtx_4090 | True | 9.697 |
| serving | qwen2.5-7b | bf16 | eng_Latn | runaway_rate_at_64 | 0.0 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | bf16 | eng_Latn | e2e_p95_stopped_at_64 | 10.762411583000357 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | fp8 | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | fp8 | guj_Gujr | e2e_p95_at_64 | 36.162381226000434 | FAIL | rtx_4090 | True | 3.514 |
| serving | qwen2.5-7b | fp8 | guj_Gujr | runaway_rate_at_64 | 0.228515625 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | fp8 | guj_Gujr | e2e_p95_stopped_at_64 | 19.65800727399983 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | fp8 | eng_Latn | knee_concurrency | 32 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | fp8 | eng_Latn | e2e_p95_at_64 | 7.694878199999948 | FAIL | rtx_4090 | True | 13.503 |
| serving | qwen2.5-7b | fp8 | eng_Latn | runaway_rate_at_64 | 0.0 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | fp8 | eng_Latn | e2e_p95_stopped_at_64 | 7.694878199999948 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | int4 | guj_Gujr | knee_concurrency | 1 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | int4 | guj_Gujr | e2e_p95_at_64 | 30.384727268999995 | FAIL | rtx_4090 | True | 4.193 |
| serving | qwen2.5-7b | int4 | guj_Gujr | runaway_rate_at_64 | 0.251953125 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | int4 | guj_Gujr | e2e_p95_stopped_at_64 | 15.96556629099996 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | int4 | eng_Latn | knee_concurrency | 32 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | int4 | eng_Latn | e2e_p95_at_64 | 9.50568502200008 | FAIL | rtx_4090 | True | 10.990 |
| serving | qwen2.5-7b | int4 | eng_Latn | runaway_rate_at_64 | 0.0 | nan | rtx_4090 | True | nan |
| serving | qwen2.5-7b | int4 | eng_Latn | e2e_p95_stopped_at_64 | 9.50568502200008 | nan | rtx_4090 | True | nan |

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


## System limitations

- **VRAM budget**: a single RTX 4090, 24 GB, run at gpu_memory_utilization 0.90 (~22 GB usable). Models above ~11B bf16 do not fit without quantization.

- **Host RAM/WSL cap**: WSL sees ~31 GB; loading a ~29.5 GB bf16 model for quantization is unsafe.

- **Kernel gaps (sm_89)**: vLLM 0.34 FP8-KV kernels are unavailable without a CUDA toolkit (nvcc) to JIT-compile; the default flashinfer-native path also fails on this stack.


## Future work

- **chrF translation metric**: run once FLORES-200 access is granted. The harness (quality.py --metrics chrf) is ready; BPB and Belebele already cover quality here.

- **Larger calibration sets**: rebuild INT4 calibration from Wikipedia (~262k-token budget vs the ~6k tokens used), then re-quantize INT4 and rerun the INT4 quality cells and H5.

- **FP8 KV-cache ablation**: enable by installing a CUDA toolkit (nvcc) for the FLASH_ATTN backend, or by upgrading vLLM to a build with precompiled FP8-KV kernels. Script ready: scripts/retry_kvfp8.sh.

- **14B model**: quantize using a GPU/CPU split or a second machine (bf16 ~29.5 GB exceeds the 24 GB budget and the WSL RAM cap).

- **Second machine (RTX 5090)**: mirror the WSL stack, run the larger sizes, and merge results; never compare latency card-to-card.
