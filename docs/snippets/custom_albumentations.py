import io
import os

import albumentations as A
import numpy as np
from PIL import Image

import forebay
from forebay import writer
from forebay.python_stage import Worker

os.makedirs("data", exist_ok=True)
images = [
    np.random.default_rng(i).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    for i in range(32)
]
with writer.Writer(
    "data/photos", {"image": writer.Image()}, overwrite=True
) as output:
    output.write({"image": images})
plan = forebay.Plan(forebay.Dataset("data/photos"), global_batch_size=8, seed=0)


def make_augment(worker: Worker) -> A.Compose:  # once per worker thread
    return A.Compose(
        [A.RandomCrop(32, 32), A.HorizontalFlip(), A.RandomBrightnessContrast()]
    )


def augment(
    sample: dict, aug: A.Compose
) -> dict:  # forebay calls this for each sample, with its thread's aug
    # the sample's own seed
    aug.set_random_seed(forebay.random.Random(sample["draw"]).seed())
    image = np.asarray(Image.open(io.BytesIO(sample["image"])))
    return {"image": aug(image=image)["image"]}


def first_batch(threads: int) -> np.ndarray:
    tuning = forebay.Tuning(python=forebay.tuning.Python(threads=threads))
    pipe = (
        forebay.Pipeline(plan)
        .python(augment, worker_init=make_augment, columns=["image"])
        .tuned(tuning)
    )
    return next(iter(pipe.to_numpy()))[1]["image"]


a, b = first_batch(threads=1), first_batch(threads=8)
same = np.array_equal(a, b)
assert same
print(a.shape, a.dtype, "the same with 1 and 8 threads:", same)
