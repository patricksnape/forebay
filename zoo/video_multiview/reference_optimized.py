"""mmaction2's test views as fast as torch, decord and OpenCV make them: a worker decodes and resizes each frame the
views need once and sends those; the GPU cuts the 15 views out of them."""
import numpy as np
import reference as R
import torch


class Frames(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import cv2
        import decord

        cv2.setNumThreads(1)
        vr = decord.VideoReader(self.files[i], num_threads=1)
        need, at = np.unique(R.test_clips(len(vr), 16, 4, 5), return_inverse=True)
        frames = vr.get_batch(need).asnumpy()
        h, w = frames.shape[1:3]
        s = 224 / min(w, h)
        rw, rh = int(w * s + 0.5), int(h * s + 0.5)
        out = np.empty((len(need), rh, rw, 3), np.uint8)
        for f, o in zip(frames, out):
            cv2.resize(f, (rw, rh), dst=o, interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(out), torch.from_numpy(at.reshape(5, 16))


def as_list(samples):
    return samples


def views(frames, at):
    """ThreeCrop of the clips `at` [5, 16] over frames [N, h, w, 3]: uint8 [15, 16, 3, 224, 224]."""
    x = frames.permute(0, 3, 1, 2)
    axis = 3 if x.shape[2] == 224 else 2
    step = (x.shape[axis] - 224) // 2
    crops = torch.stack([x.narrow(axis, d, 224) for d in (0, 2 * step, step)])  # (mmaction's order)
    return crops[:, at].transpose(0, 1).flatten(0, 1)


def loader(files, videos, workers, prefetch):
    dl = torch.utils.data.DataLoader(Frames(files), batch_size=videos, shuffle=True, num_workers=workers,
                                     prefetch_factor=prefetch, pin_memory=True, drop_last=True,
                                     persistent_workers=True, collate_fn=as_list)
    while True:
        for samples in dl:
            yield (torch.cat([views(f.cuda(non_blocking=True), a.cuda(non_blocking=True)) for f, a in samples]),)
