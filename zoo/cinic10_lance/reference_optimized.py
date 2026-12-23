"""CINIC-10 from Lance as fast as torch makes it: a worker takes its whole batch of rows in one Lance `take`
(`__getitems__`) and decodes with OpenCV; the GPU flips and normalises."""
import lance
import numpy as np
import torch
from reference import CLASSES, MEAN, STD


class Batches(torch.utils.data.Dataset):
    def __init__(self, uri):
        self.ds = lance.dataset(uri)
        self.index = {c: i for i, c in enumerate(CLASSES)}

    def __len__(self):
        return self.ds.count_rows()

    def __getitems__(self, rows):
        import cv2

        cv2.setNumThreads(1)
        t = self.ds.take(rows, columns=["image", "label"])
        out = np.empty((len(rows), 32, 32, 3), np.uint8)
        for o, png in zip(out, t.column("image").to_pylist()):
            img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            o[:] = img if img.shape == o.shape else cv2.resize(img, (32, 32), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(out), torch.tensor([self.index[c] for c in t.column("label").to_pylist()])


def as_is(batch):
    return batch


def loader(uri, batch, workers, prefetch, flip=0.5):
    dl = torch.utils.data.DataLoader(Batches(uri), batch_size=batch, shuffle=True, num_workers=workers,
                                     prefetch_factor=prefetch, pin_memory=True, persistent_workers=True,
                                     collate_fn=as_is, multiprocessing_context="spawn")
    mean, std = (255 * torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in (MEAN, STD))
    while True:
        for x, y in dl:
            x = x.cuda(non_blocking=True).permute(0, 3, 1, 2).flip(1).float()  # (BGR -> RGB)
            x = torch.where(torch.rand(len(x), 1, 1, 1, device="cuda") < flip, x.flip(3), x)
            yield x.sub_(mean).div_(std), y.cuda(non_blocking=True)
