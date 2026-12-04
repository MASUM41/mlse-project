import os, sys, time
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
CACHE = "/home/masum/hf-cache"
os.makedirs(CACHE, exist_ok=True)

from huggingface_hub import hf_hub_download, list_repo_files, whoami

try:
    print(f"[auth] {whoami().get('name')}", flush=True)
except Exception as e:
    print(f"[auth] {e}", flush=True)

M = "Qwen/Qwen2.5-14B-Instruct"
files = [f for f in list_repo_files(M) if f.endswith((".safetensors", ".json", ".txt", ".model"))]
for f in files:
    for attempt in range(1, 6):
        try:
            p = hf_hub_download(M, f, cache_dir=CACHE)
            print(f"[{time.strftime('%H:%M:%S')}] OK {f} ({os.path.getsize(p)/1e6:.0f} MB)", flush=True)
            break
        except Exception as e:
            print(f"  attempt {attempt} {f}: {type(e).__name__}: {str(e)[:100]}", flush=True)
            time.sleep(15)
print("14B DOWNLOAD COMPLETE", flush=True)
