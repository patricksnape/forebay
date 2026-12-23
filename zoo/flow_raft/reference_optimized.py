"""RAFT's Sintel input as fast as torch and OpenCV make it: the workers read the files (cv2.imread, np.fromfile) and
make FlowAugmentor's draws, in its order from the same generators; the GPU does its colour jitter, eraser, rescale,
flips and crop."""
import numpy as np
import torch
import torch.nn.functional as F


class Pairs(torch.utils.data.Dataset):
    """`pairs`: (image 1, image 2, flow) paths; `crop` and `scale` as FlowAugmentor takes them."""

    def __init__(self, pairs, crop, scale):
        from torchvision.transforms import ColorJitter

        self.pairs, self.crop, self.scale = pairs, crop, scale
        self.jitter = ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.5 / 3.14)

    def __len__(self):
        return len(self.pairs)

    def draw(self, ht, wd):
        """FlowAugmentor.__call__'s draws for one (ht, wd) sample."""
        rng, j = np.random, self.jitter
        jitters = [j.get_params(j.brightness, j.contrast, j.saturation, j.hue)
                   for _ in range(2 if rng.rand() < 0.2 else 1)]
        boxes = []
        if rng.rand() < 0.5:
            boxes = [(rng.randint(0, wd), rng.randint(0, ht), rng.randint(50, 100), rng.randint(50, 100))
                     for _ in range(rng.randint(1, 3))]
        low = max((self.crop[0] + 8) / ht, (self.crop[1] + 8) / wd)
        sx = sy = 2 ** rng.uniform(*self.scale)
        if rng.rand() < 0.8:
            sx *= 2 ** rng.uniform(-0.2, 0.2)
            sy *= 2 ** rng.uniform(-0.2, 0.2)
        sx, sy = max(sx, low), max(sy, low)
        size = (ht, wd)
        if rng.rand() < 0.8:
            size = (round(ht * sy), round(wd * sx))
        else:
            sx = sy = 1.0
        flips = (rng.rand() < 0.5, rng.rand() < 0.1)
        y0, x0 = rng.randint(0, size[0] - self.crop[0]), rng.randint(0, size[1] - self.crop[1])
        return jitters, boxes, (sx, sy), size, flips, (y0, x0)

    def __getitem__(self, i):
        import cv2

        cv2.setNumThreads(1)
        a, b, f = self.pairs[i]
        img1, img2 = cv2.imread(a, cv2.IMREAD_COLOR), cv2.imread(b, cv2.IMREAD_COLOR)
        ht, wd = img1.shape[:2]
        flow = np.fromfile(f, np.float32, offset=12).reshape(ht, wd, 2)
        return torch.from_numpy(np.stack([img1, img2])), torch.from_numpy(flow), self.draw(ht, wd)


def _jitter(x, params):
    import torchvision.transforms.v2.functional as TF

    order, *factors = params
    ops = (TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue)
    for k in order.tolist():
        x = ops[k](x, factors[k])
    return x


def augment(imgs, flow, draw, crop):
    """One sample on the GPU: imgs uint8 BGR [2, H, W, 3], flow [H, W, 2] -> float32 [2, 3, h, w], [2, h, w]."""
    jitters, boxes, scale, size, flips, (y0, x0) = draw
    x = imgs.permute(0, 3, 1, 2).flip(1)
    if len(jitters) == 2:  # (each frame its own colours)
        x = torch.cat([_jitter(x[:1], jitters[0]), _jitter(x[1:], jitters[1])])
    else:  # (one image of both frames, so that contrast has one mean)
        x = torch.cat(_jitter(torch.cat([x[:1], x[1:]], 2), jitters[0]).chunk(2, 2))
    if boxes:
        mean = x[1].float().mean((1, 2)).to(torch.uint8)[:, None, None]
        for bx, by, dx, dy in boxes:
            x[1, :, by:by + dy, bx:bx + dx] = mean
    x, f = x.float(), flow.permute(2, 0, 1)[None]
    # Only the crop is resampled: its output pixel centres, in source pixels (cv2.resize's INTER_LINEAR).
    ys = torch.arange(y0, y0 + crop[0], device=x.device, dtype=torch.float32)
    xs = torch.arange(x0, x0 + crop[1], device=x.device, dtype=torch.float32)
    if flips[1]:
        ys = size[0] - 1 - ys
    if flips[0]:
        xs = size[1] - 1 - xs
    # (cv2 maps by the scales it is given, not by the ratio of the rounded sizes)
    grid = torch.stack(torch.meshgrid((2 * xs + 1) / (scale[0] * flow.shape[1]) - 1,
                                      (2 * ys + 1) / (scale[1] * flow.shape[0]) - 1, indexing="xy"), -1)
    kw = dict(mode="bilinear", padding_mode="border", align_corners=False)
    x = F.grid_sample(x, grid[None].expand(2, -1, -1, -1), **kw).round_()
    f = F.grid_sample(f, grid[None], **kw)[0]
    sign = [scale[0] * (-1 if flips[0] else 1), scale[1] * (-1 if flips[1] else 1)]
    return x, f * torch.tensor(sign, device=f.device, dtype=f.dtype)[:, None, None]


def as_list(samples):
    return samples


def loader(pairs, batch, workers, prefetch, crop=(368, 768), scale=(-0.2, 0.6)):
    dl = torch.utils.data.DataLoader(Pairs(pairs, crop, scale), batch_size=batch, shuffle=True, num_workers=workers,
                                     prefetch_factor=prefetch, pin_memory=True, drop_last=True,
                                     persistent_workers=True, collate_fn=as_list)
    while True:
        for samples in dl:
            out = [augment(i.cuda(non_blocking=True), f.cuda(non_blocking=True), d, crop) for i, f, d in samples]
            imgs, flow = torch.stack([o[0] for o in out], 1), torch.stack([o[1] for o in out])
            valid = ((flow[:, 0].abs() < 1000) & (flow[:, 1].abs() < 1000)).float()
            yield imgs[0], imgs[1], flow, valid
