"""RwSa's WFLW input as fast as torch and OpenCV make it, over RwSa's own AlignmentDataset: the same draws from its
Augmentation classes, but the flip is part of the one warp, the images travel as uint8, and the GPU normalises them
and draws the heatmaps."""
import random

import numpy as np
import torch


class Faces(torch.utils.data.Dataset):
    """`official`: reference.dataset(...)."""

    def __init__(self, official):
        self.aug, self.size = official.augmentation, official.image_size[0]
        it = official.items
        self.paths = [f"{official.image_dir}/{p}" for p in it[:, 0]]
        self.points = np.stack([np.array(p.split(","), np.float32).reshape(-1, 2) for p in it[:, 2]])
        self.box = it[:, 3:6].astype(float)  # (scale, centre x, centre y)
        self.order = np.arange(self.points.shape[1])
        for i, j in self.aug._flip.flip_mapping:
            self.order[i], self.order[j] = j, i

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import cv2

        cv2.setNumThreads(1)
        img, pts, (scale, cx, cy) = cv2.imread(self.paths[i], cv2.IMREAD_COLOR), self.points[i], self.box[i]
        aug, train = self.aug, self.aug.is_train and random.random() < self.aug.aug_prob
        M = np.eye(3)
        if train:
            if random.random() < aug._flip.random_rate:
                last = img.shape[1] - 1
                M[0] = -1, 0, last
                pts, cx = pts[self.order] * np.float32([-1, 1]) + np.float32([last, 0]), last - cx
            geo = aug._randomGeometryMatrix.process()
        crop = aug._cropMatrix.process(scale, cx, cy)
        if train:
            crop = geo @ crop
        pts = pts @ crop[:2, :2].T + crop[:2, 2]
        img = cv2.warpPerspective(img, crop @ M, (self.size, self.size), flags=cv2.INTER_LINEAR, borderValue=0)
        if train:
            img = aug._randomTexture.process(img)
        return torch.from_numpy(img), torch.from_numpy(pts.astype(np.float32))


def heatmaps(points, size, sigma=1.5, stride=4):
    """encoder_default.generate_heatmap for points [B, K, 2] on the GPU: [B, K, size / 4, size / 4].

    Its Gaussian is a 10 x 10 window at integer pixels, and its bilinear downsampling by 4 is the mean of the two
    middle pixels of each cell in each axis, so a heatmap is the product of one profile per axis."""
    first = torch.trunc(points.clamp(0, size - 1) - 3 * sigma)[..., None]
    at = torch.arange(size // stride, device=points.device) * stride - first
    profile = 0
    for middle in (1, 2):
        x = at + middle
        profile = profile + 0.5 * torch.exp(-((x - 5) ** 2) / (2 * sigma**2)) * ((x >= 0) & (x < 10))
    return profile[:, :, 1, :, None] * profile[:, :, 0, None, :]


def loader(official, batch, workers, prefetch):
    dl = torch.utils.data.DataLoader(Faces(official), batch_size=batch, shuffle=True, num_workers=workers,
                                     prefetch_factor=prefetch, pin_memory=True, drop_last=True,
                                     persistent_workers=True)
    size = official.image_size[0]
    while True:
        for img, pts in dl:
            img, pts = img.cuda(non_blocking=True), pts.cuda(non_blocking=True)
            x = img.permute(0, 3, 1, 2).contiguous().float().sub_(127.5).mul_(1 / 127.5)
            yield x, heatmaps(pts, size), (2 * pts + 1) / size - 1
