import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import list_repo_files
for m in ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
    print(f"=== {m} ===")
    for f in list_repo_files(m):
        print(" ", f)
