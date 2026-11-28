import os

import numpy as np

import forebay as fb
from forebay.tools.index_files import File, index_table

# Files with a 12-byte header, then a float32 payload (like a Middlebury .flo): two payloads per
# pair, and one file shared by both rows of a pair (a "final" and a "clean" render, one flow).
root = "data/ing_table"
os.makedirs(root, exist_ok=True)
for i in range(4):
    with open(f"{root}/flow{i}.bin", "wb") as f:
        f.write(b"H" * 12 + np.full((4, 4), i, np.float32).tobytes())
    for kind in ("clean", "final"):
        with open(f"{root}/{kind}{i}.bin", "wb") as f:
            f.write(np.full((4, 4), 10 * i, np.float32).tobytes())

rows = [{"img": f"{kind}{i}.bin", "flow": f"flow{i}.bin", "pass": kind, "scene": f"s{i}"}
        for i in range(4) for kind in ("clean", "final")]
index_table(root, rows, files={"img": File(), "flow": File(offset=12)})

ds = fb.Dataset(root)
print(sorted(fb.attributes(ds).keys()), fb.attributes(ds).rows, "rows")
pipe = (fb.Pipeline(fb.Plan(ds, batch=4, seed=0, shuffle=fb.Shuffle.NONE))
        .tensor("img", fb.DType.FLOAT32, (4, 4)).tensor("flow", fb.DType.FLOAT32, (4, 4)).to_torch("cuda:0"))
for step, batch in pipe:
    print(batch["img"].shape, batch["img"][:, 0, 0].tolist(), batch["flow"][:, 0, 0].tolist())
    break
