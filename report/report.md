# Gujarati vs English under a 24 GB GPU limit

_Generated 2026-11-29T20:11:09.936018+00:00 from `results/raw/`._

**Thresholds version 1** (frozen before results).

## Environment

- GPU: ['NVIDIA GeForce RTX 4090']
- Python 3.13.15, torch 2.11.0+cu128, transformers 5.16.1, vllm None
- git 6d627b2f846549692330163ec76668c27431ef68

## Hypotheses (pre-registered)

| hypothesis | status |
|---|---|
| H1 | PASS |
| H2 | PASS |

- **H3**: pending (needs GPU grid)

- **H4**: pending (needs GPU grid)

- **H5**: pending (needs GPU grid)

## Experiment 1 — tokenizer inflation

_corpus: opus100_

| tokenizer | vocab_size | n_sentences | ratio_mean | ratio_median | ratio_p5 | ratio_p95 | byte_fallback_mean | roundtrip_failures |
|---|---|---|---|---|---|---|---|---|
| qwen2.5 | 151643 | 2000 | 7.501 | 7.000 | 1.200 | 14.000 | 0.731 | 0 |
| mistral | 32768 | 2000 | 9.298 | 8.769 | 1.200 | 17.342 | 0.773 | 0 |
| sarvam | 68096 | 2000 | 1.513 | 1.317 | 0.667 | 3.000 | 0.018 | 0 |
| gpt2-bytelvl | 50257 | 2000 | 11.883 | 11.239 | 1.248 | 22.000 | 0.866 | 0 |
| xlm-roberta | 250002 | 2000 | 1.786 | 1.500 | 1.000 | 3.500 | 0.025 | 2 |
| bert-multilingual | 119547 | 2000 | 2.945 | 2.623 | 1.000 | 6.000 | 0.000 | 746 |


> **Data-quality flag (sanity 10.2):** these tokenizers fail decode(encode(x))==x on Gujarati and their ratios should be treated as suspect: xlm-roberta (2), bert-multilingual (746).

![token inflation](../figures/01_token_inflation_opus100.png)

## Experiment 2 — memory model

| model | quant | lang | weights_gb | kv_pool_gb | max_concurrency |
|---|---|---|---|---|---|
| qwen2.5-1.5b | bf16 | eng_Latn | 3.080 | 17.020 | 5300.094 |
| qwen2.5-1.5b | bf16 | guj_Gujr | 3.080 | 17.020 | 1141.559 |
| qwen2.5-1.5b | fp8 | eng_Latn | 1.540 | 18.560 | 5779.656 |
| qwen2.5-1.5b | fp8 | guj_Gujr | 1.540 | 18.560 | 1244.849 |
| qwen2.5-1.5b | int8 | eng_Latn | 1.540 | 18.560 | 5779.656 |
| qwen2.5-1.5b | int8 | guj_Gujr | 1.540 | 18.560 | 1244.849 |
| qwen2.5-1.5b | int4 | eng_Latn | 0.828 | 19.272 | 6001.453 |
| qwen2.5-1.5b | int4 | guj_Gujr | 0.828 | 19.272 | 1292.621 |
| qwen2.5-3b | bf16 | eng_Latn | 6.180 | 13.920 | 3371.466 |
| qwen2.5-3b | bf16 | guj_Gujr | 6.180 | 13.920 | 726.162 |
| qwen2.5-3b | fp8 | eng_Latn | 3.090 | 17.010 | 4119.873 |
| qwen2.5-3b | fp8 | guj_Gujr | 3.090 | 17.010 | 887.357 |
| qwen2.5-3b | int8 | eng_Latn | 3.090 | 17.010 | 4119.873 |
| qwen2.5-3b | int8 | guj_Gujr | 3.090 | 17.010 | 887.357 |
| qwen2.5-3b | int4 | eng_Latn | 1.661 | 18.439 | 4466.011 |
| qwen2.5-3b | int4 | guj_Gujr | 1.661 | 18.439 | 961.910 |
| qwen2.5-7b | bf16 | eng_Latn | 15.240 | 4.860 | 756.711 |
| qwen2.5-7b | bf16 | guj_Gujr | 15.240 | 4.860 | 162.984 |
| qwen2.5-7b | fp8 | eng_Latn | 7.620 | 12.480 | 1943.160 |
| qwen2.5-7b | fp8 | guj_Gujr | 7.620 | 12.480 | 418.527 |
| qwen2.5-7b | int8 | eng_Latn | 7.620 | 12.480 | 1943.160 |
| qwen2.5-7b | int8 | guj_Gujr | 7.620 | 12.480 | 418.527 |
| qwen2.5-7b | int4 | eng_Latn | 4.096 | 16.004 | 2491.893 |
| qwen2.5-7b | int4 | guj_Gujr | 4.096 | 16.004 | 536.715 |
| qwen2.5-14b | bf16 | eng_Latn | 29.540 | 0.000 | -428.699 |
| qwen2.5-14b | bf16 | guj_Gujr | 29.540 | 0.000 | -92.335 |
| qwen2.5-14b | fp8 | eng_Latn | 14.770 | 5.330 | 242.052 |
| qwen2.5-14b | fp8 | guj_Gujr | 14.770 | 5.330 | 52.134 |
| qwen2.5-14b | int8 | eng_Latn | 14.770 | 5.330 | 242.052 |
| qwen2.5-14b | int8 | guj_Gujr | 14.770 | 5.330 | 52.134 |
| qwen2.5-14b | int4 | eng_Latn | 7.939 | 12.161 | 552.274 |
| qwen2.5-14b | int4 | guj_Gujr | 7.939 | 12.161 | 118.951 |

## Decision table (section 7)

| section | model | quant | lang | metric | value | machine | pass_fail | weights_gb | kv_pool_gb |
|---|---|---|---|---|---|---|---|---|---|
| tokenizer | bert-multilingual | - | guj_Gujr | inflation_ratio_median | 2.362 | A | FAIL | nan | nan |
| tokenizer | gpt2-bytelvl | - | guj_Gujr | inflation_ratio_median | 12.362 | A | FAIL | nan | nan |
| tokenizer | mistral | - | guj_Gujr | inflation_ratio_median | 8.689 | A | FAIL | nan | nan |
| tokenizer | qwen2.5 | - | guj_Gujr | inflation_ratio_median | 6.878 | A | FAIL | nan | nan |
| tokenizer | sarvam | - | guj_Gujr | inflation_ratio_median | 1.220 | A | PASS | nan | nan |
| tokenizer | xlm-roberta | - | guj_Gujr | inflation_ratio_median | 1.419 | A | PASS | nan | nan |
| memory | qwen2.5-1.5b | bf16 | eng_Latn | max_concurrency | 5300.094 | A | nan | 3.080 | 17.020 |
| memory | qwen2.5-1.5b | bf16 | guj_Gujr | max_concurrency | 1141.559 | A | nan | 3.080 | 17.020 |
| memory | qwen2.5-1.5b | fp8 | eng_Latn | max_concurrency | 5779.656 | A | nan | 1.540 | 18.560 |
| memory | qwen2.5-1.5b | fp8 | guj_Gujr | max_concurrency | 1244.849 | A | nan | 1.540 | 18.560 |
| memory | qwen2.5-1.5b | int8 | eng_Latn | max_concurrency | 5779.656 | A | nan | 1.540 | 18.560 |
| memory | qwen2.5-1.5b | int8 | guj_Gujr | max_concurrency | 1244.849 | A | nan | 1.540 | 18.560 |
| memory | qwen2.5-1.5b | int4 | eng_Latn | max_concurrency | 6001.453 | A | nan | 0.828 | 19.272 |
| memory | qwen2.5-1.5b | int4 | guj_Gujr | max_concurrency | 1292.621 | A | nan | 0.828 | 19.272 |
| memory | qwen2.5-3b | bf16 | eng_Latn | max_concurrency | 3371.466 | A | nan | 6.180 | 13.920 |
| memory | qwen2.5-3b | bf16 | guj_Gujr | max_concurrency | 726.162 | A | nan | 6.180 | 13.920 |
| memory | qwen2.5-3b | fp8 | eng_Latn | max_concurrency | 4119.873 | A | nan | 3.090 | 17.010 |
| memory | qwen2.5-3b | fp8 | guj_Gujr | max_concurrency | 887.357 | A | nan | 3.090 | 17.010 |
| memory | qwen2.5-3b | int8 | eng_Latn | max_concurrency | 4119.873 | A | nan | 3.090 | 17.010 |
| memory | qwen2.5-3b | int8 | guj_Gujr | max_concurrency | 887.357 | A | nan | 3.090 | 17.010 |
| memory | qwen2.5-3b | int4 | eng_Latn | max_concurrency | 4466.011 | A | nan | 1.661 | 18.439 |
| memory | qwen2.5-3b | int4 | guj_Gujr | max_concurrency | 961.910 | A | nan | 1.661 | 18.439 |
| memory | qwen2.5-7b | bf16 | eng_Latn | max_concurrency | 756.711 | A | nan | 15.240 | 4.860 |
| memory | qwen2.5-7b | bf16 | guj_Gujr | max_concurrency | 162.984 | A | nan | 15.240 | 4.860 |
| memory | qwen2.5-7b | fp8 | eng_Latn | max_concurrency | 1943.160 | A | nan | 7.620 | 12.480 |
| memory | qwen2.5-7b | fp8 | guj_Gujr | max_concurrency | 418.527 | A | nan | 7.620 | 12.480 |
| memory | qwen2.5-7b | int8 | eng_Latn | max_concurrency | 1943.160 | A | nan | 7.620 | 12.480 |
| memory | qwen2.5-7b | int8 | guj_Gujr | max_concurrency | 418.527 | A | nan | 7.620 | 12.480 |
| memory | qwen2.5-7b | int4 | eng_Latn | max_concurrency | 2491.893 | A | nan | 4.096 | 16.004 |
| memory | qwen2.5-7b | int4 | guj_Gujr | max_concurrency | 536.715 | A | nan | 4.096 | 16.004 |
| memory | qwen2.5-14b | bf16 | eng_Latn | max_concurrency | -428.699 | A | nan | 29.540 | 0.000 |
| memory | qwen2.5-14b | bf16 | guj_Gujr | max_concurrency | -92.335 | A | nan | 29.540 | 0.000 |
| memory | qwen2.5-14b | fp8 | eng_Latn | max_concurrency | 242.052 | A | nan | 14.770 | 5.330 |
| memory | qwen2.5-14b | fp8 | guj_Gujr | max_concurrency | 52.134 | A | nan | 14.770 | 5.330 |
| memory | qwen2.5-14b | int8 | eng_Latn | max_concurrency | 242.052 | A | nan | 14.770 | 5.330 |
| memory | qwen2.5-14b | int8 | guj_Gujr | max_concurrency | 52.134 | A | nan | 14.770 | 5.330 |
| memory | qwen2.5-14b | int4 | eng_Latn | max_concurrency | 552.274 | A | nan | 7.939 | 12.161 |
| memory | qwen2.5-14b | int4 | guj_Gujr | max_concurrency | 118.951 | A | nan | 7.939 | 12.161 |


## Pending

- Exp 3 serving (TTFT/TPOT/e2e, throughput, knee) — needs vLLM grid

- Exp 4 quality (BPB, chrF++, Belebele w/ CIs) — needs GPU grid

- Exp 5 calibration ablation — needs INT4 + larger calibration corpus
