import os

import numpy as np
from PIL import Image

import forebay

rng = np.random.default_rng(0)
os.makedirs("data/colour/a", exist_ok=True)
for i in range(16):
    Image.fromarray(rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)).save(
        f"data/colour/a/{i:02d}.png"
    )
forebay.index.files(
    "data/colour_ds",
    "data/colour/**/*.png",
    fields_from_path=forebay.index.IMAGE_FOLDER,
)

plan = forebay.Plan(
    forebay.Dataset("data/colour_ds"), global_batch_size=16, seed=0
)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(
        forebay.RandomResizedCrop(64),
        forebay.HFlip(),
        forebay.ColorJitter(brightness=0.4, contrast=0.4),
        forebay.Grayscale(),
        # one mean and one standard deviation, for the one channel
        forebay.Normalize((0.5,), (0.25,)),
    )
    .to_numpy()
)
step, batch = next(pipe.steps())
print(batch["image"].shape, batch["image"].dtype)
