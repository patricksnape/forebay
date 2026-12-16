import json
import os

import forebay

os.makedirs("data/ing_caps", exist_ok=True)
with open("data/ing_caps/a.jsonl", "w") as f:
    for i in range(6):
        f.write(json.dumps({"caption": f"a photo {i}", "score": i / 10}) + "\n")

forebay.index.lines(
    "data/ing_lines", "data/ing_caps/*.jsonl", fields=["caption", "score"]
)
ds = forebay.Dataset("data/ing_lines")
a = forebay.attributes(ds)
print(sorted(a.keys()), a.rows, "rows")
pipe = (
    forebay.Pipeline(
        forebay.Plan(
            ds, global_batch_size=3, seed=0, shuffle=forebay.Shuffle.NONE
        )
    )
    .python(lambda s: {"n": len(bytes(s["line"]))}, columns=["line"])
    .to_numpy(0)
)
for step, batch in pipe:
    print(step, batch["n"].ravel(), batch["row"].tolist())
    break
