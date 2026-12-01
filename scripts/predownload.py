import os, sys, time
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
CACHE = "/home/masum/hf-cache"
os.makedirs(CACHE, exist_ok=True)

from huggingface_hub import hf_hub_download, list_repo_files, whoami

try:
    print(f"[auth] {whoami().get('name')}", flush=True)
except Exception as e:
    print(f"[auth] FAILED: {e}", flush=True)

MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]

for m in MODELS:
    print(f"=== {m} ===", flush=True)
    files = list_repo_files(m)
    need = [f for f in files if f.endswith((".safetensors", ".json", ".txt", ".model"))]
    for f in need:
        for attempt in range(1, 6):
            try:
                p = hf_hub_download(m, f, cache_dir=CACHE)
                sz = os.path.getsize(p) if os.path.exists(p) else 0
                print(f"  OK {f} ({sz/1e6:.0f} MB)", flush=True)
                break
            except Exception as e:
                print(f"  attempt {attempt} {f}: {type(e).__name__}: {str(e)[:100]}", flush=True)
                time.sleep(15)
        else:
            print(f"  FAILED {f}", flush=True)
print("ALL COMPLETE", flush=True)
