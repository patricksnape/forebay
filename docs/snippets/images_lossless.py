import os

import numpy as np
from PIL import Image

import forebay

# 16 images stored losslessly twice: as FBZC (forebay.writer.encode_blob) and as
# PNG.
src = [
    np.asarray(
        Image.open(f"data/images/cat/{i:03d}.jpg")
        .convert("RGB")
        .resize((64, 64))
    )
    for i in range(16)
]
os.makedirs("data/lossless", exist_ok=True)
for i, a in enumerate(src):
    with open(f"data/lossless/{i}.fbzc", "wb") as f:
        f.write(forebay.writer.encode_blob(a))
    Image.fromarray(a).save(f"data/lossless/{i}.png")
root = "data/lossless_ds"
rows = {
    c: [os.path.abspath(f"data/lossless/{i}.{c}") for i in range(16)]
    for c in ("fbzc", "png")
}
forebay.index.table(
    root,
    rows,
    file_columns={"fbzc": forebay.index.File(), "png": forebay.index.File()},
)
ds = forebay.Dataset(root)
# inferred from the extensions
print({c: k.codec.value for c, k in forebay.kinds.kinds(ds).items()})

plan = forebay.Plan(
    ds, global_batch_size=16, seed=0, shuffle=forebay.Shuffle.NONE
)
for column, fmt in (
    ("fbzc", forebay.ImageFormat.FBZC),
    ("png", forebay.ImageFormat.AUTO),
):
    pipe = (
        forebay.Pipeline(plan, forebay.Image(column=column, format=fmt))
        .transform(forebay.Resize((64, 64)), columns=[column])
        .to_torch("cuda:0")
    )
    for step, batch in pipe.steps():
        got = batch[column].permute(0, 2, 3, 1).cpu().numpy()
        size = os.path.getsize(f"data/lossless/0.{column}")
        exact = bool((got == np.stack(src)).all())
        assert exact
        print(
            f"{column}: {tuple(batch[column].shape)} exact: {exact}, image 0 is {size} bytes"
        )
        break
