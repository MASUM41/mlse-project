import os, json, urllib.request
os.environ["HF_HUB_DISABLE_XET"] = "1"
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
# longest passage from belebele_flores
lines = open("/mnt/c/Users/masum/gujarati-24gb/data/processed/belebele_flores/devtest_en.txt", encoding="utf-8").read().splitlines()
print("n passages:", len(lines), "| avg chars:", sum(len(x) for x in lines)//len(lines))
src = lines[0]
sys = "You are a professional translator. Translate the user's sentence. Output only the translation, with no notes or explanations."
p = t.apply_chat_template([{"role":"system","content":sys},{"role":"user","content":f"Translate the following English sentence into Gujarati.\n\nEnglish: {src}\nGujarati:"}], tokenize=False, add_generation_prompt=True)
body = {"model":"qwen2.5-1.5b_bf16","prompt":p,"max_tokens":300,"temperature":0,"stop":["\n"]}
req = urllib.request.Request("http://127.0.0.1:8000/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
o = json.load(urllib.request.urlopen(req))["choices"][0]
print("finish:", o["finish_reason"])
print("en src:", src[:120])
print("gu out:", o["text"][:200])
