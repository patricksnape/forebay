# A torch Dataset whose __getitem__ reads files, next to the same sample
# function run on forebay's plan and IO.
import io
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import forebay

ds = forebay.Dataset("data/ds")  # the toy ImageFolder, indexed in place


# In torch the dataset is a Python object, and __getitem__ opens, decodes and
# transforms each file.
class Files(Dataset):
    def __init__(self, paths: list[str], labels: list[int]) -> None:
        self.paths, self.labels = paths, labels

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict[str, Any]:
        img = Image.open(self.paths[i]).convert("RGB").resize((32, 32))
        return {
            "img": torch.from_numpy(np.asarray(img).copy()),
            "label": self.labels[i],
        }


paths = [
    f"data/images/{c}/{i:03d}.jpg"
    for c in ("cat", "dog", "fox", "owl")
    for i in range(64)
]
tds = Files(paths, [int(c) for c in forebay.attributes(ds)["label"]])
# With num_workers=2, the DataLoader would fork worker processes here.
batch = next(iter(DataLoader(tds, batch_size=32, shuffle=True)))
print("torch  :", {k: (tuple(v.shape), str(v.dtype)) for k, v in batch.items()})


# In forebay the same function runs per sample on forebay's threads. The file's
# bytes arrive already read, with ranged and coalesced reads ahead of time, and
# the plan decides the order, the ranks and where to resume.
def get(sample: dict[str, Any]) -> dict[str, Any]:
    img = (
        Image.open(io.BytesIO(bytes(sample["image"])))
        .convert("RGB")
        .resize((32, 32))
    )
    return {"img": np.asarray(img), "label": sample["label"]}


pipe = forebay.Pipeline(
    forebay.Plan(ds, global_batch_size=32, seed=0),
    forebay.Fields("label"),  # the attributes the sample dict carries
    forebay.Python(get, columns=["image"], device="cuda:0"),
).tuned(forebay.Tuning(python=forebay.tuning.Python(threads=4)))
step, batch = next(pipe.steps())
print(
    "forebay:",
    {
        k: (tuple(v.shape), str(v.dtype), v.device.type)
        for k, v in batch.items()
        if k in ("img", "label")
    },
)
