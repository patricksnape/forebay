# A torch Dataset with __getitem__ over files, and the same sample function on forebay's plan and IO.
import io

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import forebay

ds = forebay.Dataset("data/ds")                                   # the toy ImageFolder, indexed in place


# torch: the dataset is a Python object; __getitem__ opens the file, decodes, transforms.
class Files(Dataset):
    def __init__(self, paths, labels):
        self.paths, self.labels = paths, labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB").resize((32, 32))
        return {"img": torch.from_numpy(np.asarray(img).copy()), "label": self.labels[i]}


paths = [f"data/images/{c}/{i:03d}.jpg" for c in ("cat", "dog", "fox", "owl") for i in range(64)]
tds = Files(paths, [int(c) for c in forebay.attributes(ds)["label"]])
batch = next(iter(DataLoader(tds, batch_size=32, shuffle=True)))     # (num_workers=2 forks processes here)
print("torch  :", {k: (tuple(v.shape), str(v.dtype)) for k, v in batch.items()})


# forebay: the same function, called per sample on forebay's threads. The file's bytes are already read
# (ranged, coalesced, ahead of time), and the plan decides the order, ranks and resume.
def get(sample):
    img = Image.open(io.BytesIO(bytes(sample["image"]))).convert("RGB").resize((32, 32))
    return {"img": np.asarray(img), "label": sample["label"]}


pipe = (forebay.Pipeline(forebay.Plan(ds, batch=32, seed=0))
        .fields("label")                                      # attributes the sample dict carries
        .python(get, columns=["image"], device="cuda:0").tuned(forebay.Tuning(python=forebay.tuning.Python(threads=4))))
step, batch = next(iter(pipe))
print("forebay:", {k: (tuple(v.shape), str(v.dtype), v.device.type) for k, v in batch.items() if k in ("img", "label")})
