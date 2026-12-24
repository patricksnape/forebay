import os

import numpy as np

import forebay
from forebay import writer

os.makedirs("data", exist_ok=True)
vectors = np.arange(24, dtype=np.float32).reshape(8, 3)
with writer.Writer(
    "data/random-vectors2", {"x": writer.Blob()}, overwrite=True
) as output:
    output.write({"x": [row.tobytes() for row in vectors]})
plan = forebay.Plan(
    forebay.Dataset("data/random-vectors2"), global_batch_size=4, seed=0
)


# forebay calls this once per sample, on its worker threads
def augment(sample: dict) -> dict:
    r = forebay.random.Random(sample["draw"])
    x = np.frombuffer(sample["x"], np.float32)
    # a library that takes a generator
    noise = r.numpy().normal(0.0, 0.1, size=3)
    with r.seeded():  # code that draws from the global generators
        flip = np.random.rand() < 0.5
    return {"x": (x[::-1] if flip else x) + noise}


def first_batch() -> np.ndarray:
    pipe = forebay.Pipeline(
        plan, forebay.Python(augment, columns=["x"])
    ).to_numpy()
    return next(pipe.steps())[1]["x"]


same = np.array_equal(first_batch(), first_batch())
assert same
print("the same draws on a second run:", same)
