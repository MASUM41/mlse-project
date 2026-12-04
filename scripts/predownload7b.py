import os, sys, time
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
CACHE = "/home/masum/hf-cache"
os.makedirs(CACHE, exist_ok=True)

from huggingface_hub import snapshot_download

MODELS = ["Qwen/Qwen2.5-7B-Instruct"]
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model"]

for m in MODELS:
    ok = False
    for attempt in range(1, 9):
        try:
            p = snapshot_download(m, allow_patterns=PATTERNS, max_workers=2)
            print(f"DONE {m} -> {p}", flush=True)
            ok = True
            break
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] attempt {attempt}: {type(e).__name__}: {str(e)[:150]}", flush=True)
            time.sleep(20)
    if not ok:
        print(f"FAILED {m}", flush=True)
        sys.exit(1)
print("ALL COMPLETE", flush=True)
