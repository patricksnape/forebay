# A toy ImageNet folder: data/imagenet/{train,val}/<wnid>/<name>.JPEG, 3
# classes, images of varied sizes.
import os

import numpy as np
from PIL import Image

rng = np.random.default_rng(0)
for split, n in (("train", 48), ("val", 8)):
    for c, wnid in enumerate(["n01440764", "n01443537", "n01484850"]):
        os.makedirs(f"data/imagenet/{split}/{wnid}", exist_ok=True)
        for i in range(n):
            h, w = (int(v) for v in rng.integers(200, 500, 2))
            y, x = np.mgrid[0:h, 0:w]
            rgb = np.stack(
                [x * 255 // w, y * 255 // h, np.full_like(x, 80 * c + i)], -1
            ).astype(np.uint8)
            Image.fromarray(rgb).save(
                f"data/imagenet/{split}/{wnid}/{wnid}_{i}.JPEG", quality=90
            )
