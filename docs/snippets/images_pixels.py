import os

import numpy as np
from PIL import Image

import forebay

# 16 single-band scans stored as 16-bit PNGs.
rng = np.random.default_rng(0)
os.makedirs("data/scans/a", exist_ok=True)
for i in range(16):
    Image.fromarray(rng.integers(0, 65536, (96, 128), dtype=np.uint16)).save(
        f"data/scans/a/{i:02d}.png"
    )
forebay.index.files(
    "data/scans_ds",
    "data/scans/**/*.png",
    fields_from_path=forebay.index.IMAGE_FOLDER,
)

plan = forebay.Plan(
    forebay.Dataset("data/scans_ds"), global_batch_size=16, seed=0
)
pipe = (
    forebay.Pipeline(
        plan,
        # the stored channels, 16-bit
        forebay.Image(
            pixels=forebay.Pixels(channels=None, dtype=forebay.DType.UINT16)
        ),
    )
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .to_numpy()
)
step, batch = next(pipe.steps())
print("raw:", batch["image"].shape, batch["image"].dtype)

# Normalize takes one mean and one standard deviation per channel, on the [0, 1]
# scale (here x / 65535).
pipe = (
    forebay.Pipeline(
        plan,
        forebay.Image(
            pixels=forebay.Pixels(channels=1, dtype=forebay.DType.UINT16)
        ),
    )
    .transform(
        forebay.RandomResizedCrop(64),
        forebay.HFlip(),
        forebay.Normalize((0.5,), (0.29,)),
    )
    .to_numpy()
)
step, batch = next(pipe.steps())
x = batch["image"]
print(
    "normalised:", x.shape, x.dtype, f"mean {x.mean():.2f}, std {x.std():.2f}"
)
