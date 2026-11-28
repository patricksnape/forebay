import io
import os
import tarfile

from PIL import Image

import forebay as fb
from forebay.tools.index_shards import index

root = "data/ing_shards"
os.makedirs(root, exist_ok=True)

# Two WebDataset shards: <key>.jpg + <key>.cls + <key>.txt make one sample.
for s in range(2):
    with tarfile.open(f"{root}/shard-{s}.tar", "w") as tf:
        for i in range(8):
            key = f"{s}{i}"
            jpg = io.BytesIO()
            Image.new("RGB", (96 + i, 64), (30 * i, 80, 160)).save(jpg, "JPEG")
            for ext, data in (("jpg", jpg.getvalue()), ("cls", str(i % 2).encode()), ("txt", f"sample {key}".encode())):
                ti = tarfile.TarInfo(f"{key}.{ext}")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))

index(root, pattern="*.tar")       # writes data/ing_shards/_forebay
ds = fb.Dataset(root)
a = fb.attributes(ds)
print(sorted(a.keys()), a.rows, "rows")
pipe = fb.Pipeline(fb.Plan(ds, batch=8, seed=0)).image(size=32).to_numpy(0)
for step, batch in pipe:
    print(batch["image"].shape, batch["label"])
    break
