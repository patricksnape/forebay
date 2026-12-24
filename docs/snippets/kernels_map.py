import io
from typing import Any

import numpy as np
from PIL import Image

import forebay

plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"), global_batch_size=8, seed=0
)


# --- .map: batch to batch, on the GPU. Queue only GPU work: the stage overlaps
# on a side stream.
def add_stats(batch: forebay.Batch) -> forebay.Batch:
    x = batch["image"].float()
    return {**batch, "mean": x.mean(dim=(1, 2, 3)), "std": x.std(dim=(1, 2, 3))}


# .item() syncs with the host, so this stage cannot overlap and runs inline.
def batch_mean(batch: forebay.Batch) -> forebay.Batch:
    return {**batch, "batch_mean": batch["image"].float().mean().item()}


pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.Resize(73), forebay.CenterCrop(64))
    .map(add_stats)
    # the flag applies to all map stages: both run inline
    .map(batch_mean, overlap=False)
    .to_torch("cuda:0")
)
for step, batch in pipe.steps():
    print(
        ".map   :",
        tuple(batch["mean"].shape),
        batch["mean"].device,
        type(batch["batch_mean"]).__name__,
    )
    break


# --- forebay.Python: per-sample Python on forebay's plan and IO. There is no
# Image source, so you decode.
def decode(sample: dict[str, Any]) -> dict[str, Any]:
    img = (
        Image.open(io.BytesIO(bytes(sample["image"])))
        .convert("RGB")
        .resize((32, 32))
    )
    # keyed by the use's draw key
    gain = 0.5 + forebay.random.uniform(sample["draw"], 300, 0)
    return {"img": np.asarray(img), "gain": gain}


py = forebay.Pipeline(
    plan, forebay.Python(decode, columns=["image"], device="cuda:0")
).to_torch(
    "cuda:0", tuning=forebay.Tuning(python=forebay.tuning.Python(threads=4))
)
for step, batch in py.steps():
    print(
        ".python:",
        {
            k: (tuple(v.shape), str(v.dtype), v.device.type)
            for k, v in batch.items()
            if k in ("img", "gain")
        },
    )
    break
