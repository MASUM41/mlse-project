import json, glob, os
for f in sorted(glob.glob("/mnt/c/Users/masum/gujarati-24gb/results/raw/quality_qwen2.5-*.json")):
    d = json.load(open(f))
    c = d.get("chrf", {})
    name = os.path.basename(f).replace("quality_", "").replace(".json", "")
    if isinstance(c, dict) and ("en->gu" in c or "skipped" in c):
        eg = c.get("en->gu", {})
        ge = c.get("gu->en", {})
        print(f"{name:28s} en->gu={eg.get('chrf','-')}  gu->en={ge.get('chrf','-')}  skipped={c.get('skipped')}")
    else:
        print(f"{name:28s} chrf={str(c)[:60]}")
