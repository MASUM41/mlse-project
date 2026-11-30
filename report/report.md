# Gujarati vs English under a 24 GB GPU limit

_Generated 2026-11-30T14:07:55.468272+00:00 from `results/raw/`._

**Thresholds version 1** (frozen before results).

## Environment

- GPU: ['NVIDIA GeForce RTX 4090']
- Python 3.13.15, torch 2.11.0+cu128, transformers 5.16.1, vllm None
- git 791748d105d27ca9996d72f326417fde2af550b1

## Hypotheses (pre-registered)

| hypothesis | status |
|---|---|
| H1 | PASS |
| H2 | PASS |
| H3 | NO_DATA |
| H4 | NO_DATA |
| H5 | NO_DATA |

- **H1** (PASS): `{"corpus": "belebele_flores", "median_of_tokenizer_medians": 8.689, "spread_p95_p5": 10.088, "per_tokenizer_median": {"gpt2-bytelvl": 12.36, "mistral": 8.69, "phi3": 10.01, "qwen2.5": 6.88, "sarvam": 1.22}, "excluded_roundtrip_failures": {"xlm-roberta": 105, "bert-multilingual": 352, "indicbert-v2": 488}}`

- **H2** (PASS): `{"fraction_below_0.9": 1.0, "min_ratio": 0.178, "max_ratio": 0.178, "note": "predicted ratio is identical in every config (it is the measured token ratio passed through arithmetic); the rule cannot fail. Treat measured serving concurrency (Exp 3 knee) as the real test."}`

- **H3** (NO_DATA): `{}`

- **H4** (NO_DATA): `{"n_comparisons": 0}`

- **H5** (NO_DATA): `{"have": []}`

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

### memory

| section | model | quant | lang | metric | value | pass_fail | weights_gb | kv_pool_gb | binding | machine |
|---|---|---|---|---|---|---|---|---|---|---|
| memory | qwen2.5-1.5b | bf16 | eng_Latn | max_concurrency | 256.000 | PASS | 3.080 | 18.601 | scheduler | A |
| memory | qwen2.5-1.5b | bf16 | guj_Gujr | max_concurrency | 256.000 | PASS | 3.080 | 18.601 | scheduler | A |
| memory | qwen2.5-1.5b | fp8 | eng_Latn | max_concurrency | 256.000 | PASS | 1.540 | 20.141 | scheduler | A |
| memory | qwen2.5-1.5b | fp8 | guj_Gujr | max_concurrency | 256.000 | PASS | 1.540 | 20.141 | scheduler | A |
| memory | qwen2.5-1.5b | int8 | eng_Latn | max_concurrency | 256.000 | PASS | 1.540 | 20.141 | scheduler | A |
| memory | qwen2.5-1.5b | int8 | guj_Gujr | max_concurrency | 256.000 | PASS | 1.540 | 20.141 | scheduler | A |
| memory | qwen2.5-1.5b | int4 | eng_Latn | max_concurrency | 256.000 | PASS | 0.828 | 20.854 | scheduler | A |
| memory | qwen2.5-1.5b | int4 | guj_Gujr | max_concurrency | 256.000 | PASS | 0.828 | 20.854 | scheduler | A |
| memory | qwen2.5-3b | bf16 | eng_Latn | max_concurrency | 256.000 | PASS | 6.180 | 15.501 | scheduler | A |
| memory | qwen2.5-3b | bf16 | guj_Gujr | max_concurrency | 256.000 | PASS | 6.180 | 15.501 | scheduler | A |
| memory | qwen2.5-3b | fp8 | eng_Latn | max_concurrency | 256.000 | PASS | 3.090 | 18.591 | scheduler | A |
| memory | qwen2.5-3b | fp8 | guj_Gujr | max_concurrency | 256.000 | PASS | 3.090 | 18.591 | scheduler | A |
| memory | qwen2.5-3b | int8 | eng_Latn | max_concurrency | 256.000 | PASS | 3.090 | 18.591 | scheduler | A |
| memory | qwen2.5-3b | int8 | guj_Gujr | max_concurrency | 256.000 | PASS | 3.090 | 18.591 | scheduler | A |
| memory | qwen2.5-3b | int4 | eng_Latn | max_concurrency | 256.000 | PASS | 1.661 | 20.021 | scheduler | A |
| memory | qwen2.5-3b | int4 | guj_Gujr | max_concurrency | 256.000 | PASS | 1.661 | 20.021 | scheduler | A |
| memory | qwen2.5-7b | bf16 | eng_Latn | max_concurrency | 256.000 | PASS | 15.240 | 6.441 | scheduler | A |
| memory | qwen2.5-7b | bf16 | guj_Gujr | max_concurrency | 188.159 | PASS | 15.240 | 6.441 | kv | A |
| memory | qwen2.5-7b | fp8 | eng_Latn | max_concurrency | 256.000 | PASS | 7.620 | 14.061 | scheduler | A |
| memory | qwen2.5-7b | fp8 | guj_Gujr | max_concurrency | 256.000 | PASS | 7.620 | 14.061 | scheduler | A |
| memory | qwen2.5-7b | int8 | eng_Latn | max_concurrency | 256.000 | PASS | 7.620 | 14.061 | scheduler | A |
| memory | qwen2.5-7b | int8 | guj_Gujr | max_concurrency | 256.000 | PASS | 7.620 | 14.061 | scheduler | A |
| memory | qwen2.5-7b | int4 | eng_Latn | max_concurrency | 256.000 | PASS | 4.096 | 17.586 | scheduler | A |
| memory | qwen2.5-7b | int4 | guj_Gujr | max_concurrency | 256.000 | PASS | 4.096 | 17.586 | scheduler | A |
| memory | qwen2.5-14b | bf16 | eng_Latn | max_concurrency | 0.000 | DOES_NOT_FIT | 29.540 | 0.000 | weights | A |
| memory | qwen2.5-14b | bf16 | guj_Gujr | max_concurrency | 0.000 | DOES_NOT_FIT | 29.540 | 0.000 | weights | A |
| memory | qwen2.5-14b | fp8 | eng_Latn | max_concurrency | 256.000 | PASS | 14.770 | 6.911 | scheduler | A |
| memory | qwen2.5-14b | fp8 | guj_Gujr | max_concurrency | 58.884 | PASS | 14.770 | 6.911 | kv | A |
| memory | qwen2.5-14b | int8 | eng_Latn | max_concurrency | 256.000 | PASS | 14.770 | 6.911 | scheduler | A |
| memory | qwen2.5-14b | int8 | guj_Gujr | max_concurrency | 58.884 | PASS | 14.770 | 6.911 | kv | A |
| memory | qwen2.5-14b | int4 | eng_Latn | max_concurrency | 256.000 | PASS | 7.939 | 13.743 | scheduler | A |
| memory | qwen2.5-14b | int4 | guj_Gujr | max_concurrency | 117.083 | PASS | 7.939 | 13.743 | kv | A |

### tokenizer

| section | model | quant | lang | metric | value | pass_fail |
|---|---|---|---|---|---|---|
| tokenizer | bert-multilingual | - | guj_Gujr | inflation_ratio_median | 2.362 | FAIL |
| tokenizer | gpt2-bytelvl | - | guj_Gujr | inflation_ratio_median | 12.362 | FAIL |
| tokenizer | indicbert-v2 | - | guj_Gujr | inflation_ratio_median | 1.186 | PASS |
| tokenizer | mistral | - | guj_Gujr | inflation_ratio_median | 8.689 | FAIL |
| tokenizer | phi3 | - | guj_Gujr | inflation_ratio_median | 10.006 | FAIL |
| tokenizer | qwen2.5 | - | guj_Gujr | inflation_ratio_median | 6.878 | FAIL |
| tokenizer | sarvam | - | guj_Gujr | inflation_ratio_median | 1.220 | PASS |
| tokenizer | xlm-roberta | - | guj_Gujr | inflation_ratio_median | 1.419 | PASS |
