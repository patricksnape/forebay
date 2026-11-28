import json
import os

import forebay as fb
from forebay.tools.index_records import index_lines

os.makedirs("data/ing_caps", exist_ok=True)
with open("data/ing_caps/a.jsonl", "w") as f:
    for i in range(6):
        f.write(json.dumps({"caption": f"a photo {i}", "score": i / 10}) + "\n")

index_lines("data/ing_lines", "data/ing_caps/*.jsonl", fields=["caption", "score"])
ds = fb.Dataset("data/ing_lines")
a = fb.attributes(ds)
print(sorted(a.keys()), a.rows, "rows")
pipe = fb.Pipeline(fb.Plan(ds, batch=3, seed=0, shuffle=fb.Shuffle.NONE)).python(
    lambda s: {"n": len(bytes(s["line"]))}, columns=["line"]).to_numpy(0)
for step, batch in pipe:
    print(step, batch["n"].ravel(), batch["row"])
    break
