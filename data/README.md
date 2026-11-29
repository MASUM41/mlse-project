# data/

Read-only downloads live in `raw/`; cleaned, aligned pairs go in `processed/`.

## FLORES-200 (`facebook/flores`, **gated**)
- Languages: `eng_Latn`, `guj_Gujr`
- `devtest` (1,012) = all reported numbers. `dev` (997) = few-shot + calibration.
- **Never mix dev and devtest.**
- The original loader may break in new `datasets` versions and the repo is gated.
  If `scripts/02_download_data.sh` fails, download FLORES+ manually and place:
  - `raw/flores/eng_Latn.devtest` / `raw/flores/guj_Gujr.devtest`
  then run the alignment step to write `processed/flores/devtest_{en,gu}.txt`.

## Belebele (`facebook/belebele`, gated)
- Same 900 multiple-choice reading-comprehension questions in both languages.
- Splits `eng_Latn`, `guj_Gujr` → `raw/belebele/{lang}.jsonl`.

## Calibration (Experiment 4 / section 8)
- FLORES `dev` en/gu (+ optional CC-100 gu / Wikipedia).
- Must **not** overlap `devtest`.
- Build sets with an **equal token budget** (not equal sentence count):
  `processed/calib_en.jsonl`, `processed/calib_gu.jsonl`, `processed/calib_mix.jsonl`
  each `{"text": "..."}`, ~262k tokens total, ≤2048 tokens/sample.

Both FLORES and Belebele are gated: create a Hugging Face **Read** token and click
"Agree to access" on each dataset page before downloading.
