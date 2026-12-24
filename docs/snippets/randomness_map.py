import os

import numpy as np

import forebay
from forebay import writer

os.makedirs("data", exist_ok=True)
vectors = np.arange(24, dtype=np.float32).reshape(8, 3)
with writer.Writer(
    "data/random-vectors", {"x": writer.Blob()}, overwrite=True
) as output:
    output.write({"x": [row.tobytes() for row in vectors]})
plan = forebay.Plan(
    forebay.Dataset("data/random-vectors"), global_batch_size=4, seed=0
)


def jitter(batch: forebay.Batch) -> forebay.Batch:
    # draws keyed by each sample's draw key
    r = forebay.random.Random(batch["draw"])
    # one factor per sample
    batch["x"] = batch["x"] * r.uniform(0.5, 1.5)[:, None]
    return batch


pipe = (
    forebay.Pipeline(
        plan, forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(3,))
    )
    .map(jitter)
    .to_numpy()
)
step, batch = next(pipe.steps())
again = (
    forebay.Pipeline(
        plan, forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(3,))
    )
    .map(jitter)
    .to_numpy()
)
same = np.array_equal(batch["x"], next(again.steps())[1]["x"])
assert same
print("the same draws on a second run:", same)
sample = pipe.item_at(int(batch["position"][2]))
item_same = np.array_equal(sample["x"], batch["x"][2])
assert item_same
print("item_at draws the same:", item_same)
