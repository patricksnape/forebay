"""detectron2's LVIS input as fast as torch makes it: the workers only decode (torchvision's libjpeg-turbo reader)
and draw the size and flip; the GPU resizes (bilinear with antialiasing, PIL's filter), flips and pads. The same
batches as reference.py's sampler gives, the same size and flip draws as the mapper's."""
import numpy as np
import torch


class Decoded(torch.utils.data.Dataset):
    """`shape(h, w)`: the training size drawn for an image of (h, w)."""

    def __init__(self, paths, shape):
        self.paths, self.shape = paths, shape

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from torchvision.io import ImageReadMode, decode_jpeg, read_file

        x = decode_jpeg(read_file(self.paths[i]), mode=ImageReadMode.RGB)
        return x, self.shape(*x.shape[1:]), np.random.rand() < 0.5


def as_list(samples):
    return samples


def image_list(samples, div=32):
    """detectron2's ImageList on the GPU: each image resized, flipped and copied into a zero canvas."""
    from torchvision.transforms.v2.functional import resize

    h, w = (-(-max(size[k] for _, size, _ in samples) // div) * div for k in (0, 1))
    out = torch.zeros(len(samples), 3, h, w, dtype=torch.uint8, device="cuda")
    for y, (x, (nh, nw), flip) in zip(out, samples):
        x = resize(x.cuda(non_blocking=True), [nh, nw], antialias=True)
        y[:, :nh, :nw] = x.flip(-1) if flip else x
    return out


def loader(paths, shape, batch_sampler, workers, prefetch):
    dl = torch.utils.data.DataLoader(Decoded(paths, shape), batch_sampler=batch_sampler, num_workers=workers,
                                     prefetch_factor=prefetch, pin_memory=True, collate_fn=as_list)
    for samples in dl:
        yield (image_list(samples),)
