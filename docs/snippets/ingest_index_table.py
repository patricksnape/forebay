import os

import numpy as np

import forebay

# Each pair of rows is a "clean" and a "final" render that share one flow file.
# The flow files have a 12-byte header before their float32 payload, like a
# Middlebury .flo.
root = "data/ing_table"
os.makedirs(root, exist_ok=True)
for i in range(4):
    with open(f"{root}/flow{i}.bin", "wb") as f:
        f.write(b"H" * 12 + np.full((4, 4), i, np.float32).tobytes())
    for kind in ("clean", "final"):
        with open(f"{root}/{kind}{i}.bin", "wb") as f:
            f.write(np.full((4, 4), 10 * i, np.float32).tobytes())

rows = [
    {
        "img": f"{kind}{i}.bin",
        "flow": f"flow{i}.bin",
        "pass": kind,
        "scene": f"s{i}",
    }
    for i in range(4)
    for kind in ("clean", "final")
]
forebay.index.table(
    root,
    rows,
    root_dir=root,  # what the rows' relative paths start from
    file_columns={
        "img": forebay.index.File(),
        "flow": forebay.index.File(offset=12),
    },
)

ds = forebay.Dataset(root)
print(
    sorted(forebay.attributes(ds).keys()), forebay.attributes(ds).rows, "rows"
)
pipe = forebay.Pipeline(
    forebay.Plan(ds, global_batch_size=4, seed=0, shuffle=forebay.Shuffle.NONE),
    # (raw files record no dtype or shape: give them)
    forebay.Tensor("img", dtype=forebay.DType.FLOAT32, shape=(4, 4)),
    forebay.Tensor("flow", dtype=forebay.DType.FLOAT32, shape=(4, 4)),
).to_torch("cuda:0")
for step, batch in pipe.steps():
    print(
        batch["img"].shape,
        batch["img"][:, 0, 0].tolist(),
        batch["flow"][:, 0, 0].tolist(),
    )
    break
