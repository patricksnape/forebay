import os

import numpy as np

import forebay
from forebay import writer


class Scans:
    """An existing map-style dataset: reads (here, makes) one deterministic
    sample per index."""

    def __len__(self) -> int:
        return 64

    def __getitem__(self, i: int) -> dict:
        # (a function of the index: the same sample every time)
        rng = np.random.default_rng(i)
        return {"scan": rng.random((16, 16), dtype=np.float32), "label": i % 4}


class JitteredScans(Scans):
    """The same dataset with a random augmentation inside __getitem__."""

    def __getitem__(self, i: int) -> dict:
        sample = super().__getitem__(i)
        sample["scan"] = sample["scan"] + np.random.normal(
            0, 0.1, (16, 16)
        ).astype(np.float32)
        return sample


schema = {"scan": writer.Tensor(np.float32, (16, 16)), "label": np.int64}
os.makedirs("data", exist_ok=True)
try:
    forebay.index.from_loader(
        "data/scans", JitteredScans(), schema, overwrite=True
    )
except ValueError as e:
    # the randomness check refuses to freeze the jitter into the data
    print(str(e).split(". ")[0])

indexed = forebay.index.from_loader(
    "data/scans", Scans(), schema, overwrite=True
)
plan = forebay.Plan(indexed.dataset, global_batch_size=8, seed=0)


def jitter(
    batch: forebay.Batch,
) -> forebay.Batch:  # the augmentation, now drawn per sample by forebay
    noise = forebay.random.Random(batch["draw"]).normal(0.0, 0.1, size=(16, 16))
    batch["scan"] = batch["scan"] + noise.astype(np.float32)
    return batch


pipe = (
    forebay.Pipeline(plan)
    .tensor("scan", forebay.DType.FLOAT32, (16, 16))
    .fields("label")
    .map(jitter)
)
step, batch = next(iter(pipe.to_numpy()))
print(batch["scan"].shape, batch["label"].tolist())
