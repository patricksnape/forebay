import os

import numpy as np
from PIL import Image

import forebay as fb
from forebay.tools.index_files import File, index_table

# 16 images stored losslessly twice: as FBZC (fb.encode_blob) and as PNG.
src = [np.asarray(Image.open(f"data/images/cat/{i:03d}.jpg").convert("RGB").resize((64, 64))) for i in range(16)]
os.makedirs("data/lossless", exist_ok=True)
for i, a in enumerate(src):
    with open(f"data/lossless/{i}.fbzc", "wb") as f:
        f.write(fb.encode_blob(a))
    Image.fromarray(a).save(f"data/lossless/{i}.png")
root = "data/lossless_ds"
rows = {c: [os.path.abspath(f"data/lossless/{i}.{c}") for i in range(16)] for c in ("fbzc", "png")}
index_table(root, rows, files={"fbzc": File(), "png": File()})
ds = fb.Dataset(root)
print({c: k.codec.value for c, k in fb.kinds(ds).items()})        # inferred from the extensions

plan = fb.Plan(ds, batch=16, seed=0, shuffle=fb.Shuffle.NONE)
for column, fmt in (("fbzc", fb.ImageFormat.FBZC), ("png", fb.ImageFormat.AUTO)):
    pipe = fb.Pipeline(plan).image(column=column, size=64, crop=fb.Crop.NONE, format=fmt).to_torch("cuda:0")
    for step, batch in pipe:
        got = batch[column].permute(0, 2, 3, 1).cpu().numpy()
        size = os.path.getsize(f"data/lossless/0.{column}")
        print(f"{column}: {tuple(batch[column].shape)} exact: {bool((got == np.stack(src)).all())}, image 0 is {size} bytes")
        break
