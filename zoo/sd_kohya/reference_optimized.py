"""kohya's bucketed input as fast as torch and OpenCV make it: the same bucket batches, resize, trim and caption ops,
with the images sent as uint8 BGR and made normalised RGB on the GPU."""
import random

import cv2
import numpy as np
import reference as K
import torch


class Images(torch.utils.data.Dataset):
    def __init__(self, paths, captions, resolutions):
        self.paths, self.captions, self.resolutions = paths, captions, resolutions

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        img = cv2.imread(self.paths[i], cv2.IMREAD_COLOR)
        img = K.trim_and_resize(img, *K.select_bucket(self.resolutions, img.shape[1], img.shape[0]))
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
        return torch.from_numpy(np.ascontiguousarray(img)), K.process_caption(self.captions[i])


def collate(samples):
    return torch.stack([x for x, _ in samples]), [c for _, c in samples]


def loader(paths, captions, resolutions, batch_sampler, workers, prefetch):
    dl = torch.utils.data.DataLoader(Images(paths, captions, resolutions), batch_sampler=batch_sampler,
                                     num_workers=workers, prefetch_factor=prefetch, pin_memory=True,
                                     collate_fn=collate)
    for x, captions in dl:
        x = x.cuda(non_blocking=True).permute(0, 3, 1, 2).flip(1)
        yield x.float().div_(127.5).sub_(1), captions
