"""The multi-camera CBGS input as fast as torch and OpenCV make it: each worker reads its cameras at the smallest
JPEG scale (1/2, 1/4 or 1/8, decoded in the DCT domain) that still covers the output, then resizes; BGR -> RGB on
the GPU. The same samples as reference.py's CBGS list."""
import numpy as np
import torch

REDUCED = {2: "IMREAD_REDUCED_COLOR_2", 4: "IMREAD_REDUCED_COLOR_4", 8: "IMREAD_REDUCED_COLOR_8"}


class MultiView(torch.utils.data.Dataset):
    """`paths`: camera -> file per row; `shapes`: camera -> its images' (height, width)."""

    def __init__(self, paths, shapes, logs, indices, size):
        self.paths, self.logs, self.indices, self.size = paths, logs, indices, size
        h, w = size
        self.scale = {c: max([k for k in REDUCED if H // k >= h and W // k >= w], default=1)
                      for c, (H, W) in shapes.items()}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        import cv2

        cv2.setNumThreads(1)
        h, w = self.size
        row = self.indices[i]
        ims = np.empty((len(self.paths), h, w, 3), np.uint8)
        for k, (c, files) in enumerate(self.paths.items()):
            flag = getattr(cv2, REDUCED.get(self.scale[c], "IMREAD_COLOR"))
            cv2.resize(cv2.imread(files[row], flag), (w, h), dst=ims[k], interpolation=cv2.INTER_AREA)
        q = row + np.arange(-5, 1)
        sweeps = np.where((q >= 0) & (self.logs[np.clip(q, 0, len(self.logs) - 1)] == self.logs[row]), q, row)
        return torch.from_numpy(ims), torch.from_numpy(sweeps)


def loader(paths, logs, indices, size, batch, workers, prefetch):
    from PIL import Image

    shapes = {c: Image.open(files[0]).size[::-1] for c, files in paths.items()}
    dl = torch.utils.data.DataLoader(MultiView(paths, shapes, logs, indices, size), batch_size=batch, shuffle=True,
                                     num_workers=workers, prefetch_factor=prefetch, pin_memory=True, drop_last=True,
                                     persistent_workers=True)
    while True:
        for ims, sweeps in dl:
            yield ims.cuda(non_blocking=True).permute(0, 1, 4, 2, 3).flip(2), sweeps  # (BGR -> RGB)
