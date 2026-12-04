import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"  # force local cache; prove no download needed
from transformers import AutoConfig
import glob

for m in ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]:
    snap = glob.glob(f"/home/masum/hf-cache/models--{m.replace('/','--')}/snapshots/*")[0]
    cfg = AutoConfig.from_pretrained(snap)
    sts = glob.glob(f"{snap}/*.safetensors")
    total = sum(os.path.getsize(f) for f in sts)
    print(f"{m}: layers={cfg.num_hidden_layers} kv_heads={getattr(cfg,'num_key_value_heads','?')} "
          f"shards={len(sts)} weights={total/1e9:.1f}GB")
