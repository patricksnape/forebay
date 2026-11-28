# A toy imbalanced set: 4 classes (cat 240, dog 100, fox 50, owl 10) of 24 x 24 JPEGs, with a `kind`, an `origin`,
# a `group` and a `quality` per image, and a tags column `objects` (the class, sometimes also a ball or a bone).
import os

import numpy as np
from PIL import Image

import forebay as fb
from forebay.tools.index_files import File, index_table

rng = np.random.default_rng(0)
counts = {"cat": 240, "dog": 100, "fox": 50, "owl": 10}
rows = []
os.makedirs("data/imb_files", exist_ok=True)
for c, (name, n) in enumerate(counts.items()):
    for i in range(n):
        path = f"data/imb_files/{name}_{i:03d}.jpg"
        px = np.full((24, 24, 3), (60 * c, 40 + i % 200, 120), np.uint8)
        Image.fromarray(px).save(path, quality=90)
        objs = [name] + (["ball"] if rng.random() < 0.3 else []) + (["bone"] if name == "dog" and rng.random() < 0.5 else [])
        rows.append({"image": os.path.abspath(path), "label": c, "kind": name, "origin": "web" if rng.random() < 0.8 else "internal",
                     "group": f"g{i % 20:02d}", "quality": round(float(rng.random()), 3), "objects": ",".join(objs)})
index_table("data/imb", rows, files={"image": File()}, scalars=["label", "kind", "origin", "group", "quality"])
fb.annotate(fb.Dataset("data/imb"), "tags").from_table(
    {"image": [r["image"] for r in rows], "objects": [r["objects"] for r in rows]}, on="image",
    columns={"objects": fb.Tags()}).commit()
