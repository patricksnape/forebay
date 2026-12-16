# A toy ImageFolder at data/images/<class>/<i>.jpg: 4 classes of 64 images each,
# in varied sizes.
import os

import numpy as np
from PIL import Image

rng = np.random.default_rng(0)
for c, name in enumerate(["cat", "dog", "fox", "owl"]):
    os.makedirs(f"data/images/{name}", exist_ok=True)
    for i in range(64):
        h, w = (int(v) for v in rng.integers(160, 400, 2))
        y, x = np.mgrid[0:h, 0:w]
        rgb = np.stack(
            [x * 255 // w, y * 255 // h, np.full_like(x, 60 * c + i)], -1
        ).astype(np.uint8)
        Image.fromarray(rgb).save(f"data/images/{name}/{i:03d}.jpg", quality=90)
