"""The STAR clip input as fast as torch and OpenCV make it, over reference_clips.StarClips' draws: the flip is part
of the one warp, and the clips travel as uint8 BGR, made RGB float on the GPU."""
import numpy as np
import torch
from reference_clips import StarClips


class Clips(StarClips):
    def warp(self, frames, flip, M, size):
        import cv2

        if flip:
            M = M @ np.array([[-1, 0, frames[0].shape[1] - 1], [0, 1, 0], [0, 0, 1.0]])
        out = np.empty((len(frames), size, size, 3), np.uint8)
        for f, o in zip(frames, out):
            cv2.warpAffine(f, M[:2], (size, size), dst=o, flags=cv2.INTER_LINEAR)
        return torch.from_numpy(out)


def loader(meta, batch, workers, prefetch):
    dl = torch.utils.data.DataLoader(Clips(meta), batch_size=batch, shuffle=True, num_workers=workers,
                                     prefetch_factor=prefetch, pin_memory=True, drop_last=True,
                                     persistent_workers=True)
    while True:
        for x, p in dl:
            x = x.cuda(non_blocking=True).permute(0, 1, 4, 2, 3).flip(2)
            yield x.float().div_(255), p.cuda(non_blocking=True)
