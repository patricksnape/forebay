import io

import numpy as np
import torch
from PIL import Image

import forebay

plan = forebay.Plan(forebay.Dataset("data/shapes/ds"), batch=8, seed=0)


# --- .map: batch -> batch, on the GPU. Queue GPU work only; it runs on a side stream, overlapped.
def add_stats(batch):
    x = batch["image"].float()
    return {**batch, "mean": x.mean(dim=(1, 2, 3)), "std": x.std(dim=(1, 2, 3))}


def batch_mean(batch):                       # a host sync (.item()): not overlappable, run it inline
    return {**batch, "batch_mean": batch["image"].float().mean().item()}


pipe = (forebay.Pipeline(plan).image(size=64, crop=forebay.Crop.CENTER)
        .map(add_stats)
        .map(batch_mean, overlap=False)      # the flag applies to all map stages: both run inline
        .to_torch("cuda:0"))
for step, batch in pipe:
    print(".map   :", tuple(batch["mean"].shape), batch["mean"].device, type(batch["batch_mean"]).__name__)
    break


# --- .python: per-sample Python on forebay's plan and IO (no image lane: you decode).
def decode(sample):
    img = Image.open(io.BytesIO(bytes(sample["image"]))).convert("RGB").resize((32, 32))
    return {"img": np.asarray(img), "gain": sample["rng"].uniform(0.5, 1.5)}    # rng: seeded per use


py = forebay.Pipeline(plan).python(decode, columns=["image"], device="cuda:0").to_torch("cuda:0", tuning=forebay.Tuning(python=forebay.tuning.Python(threads=4)))
for step, batch in py:
    print(".python:", {k: (tuple(v.shape), str(v.dtype), v.device.type) for k, v in batch.items() if k in ("img", "gain")})
    break
