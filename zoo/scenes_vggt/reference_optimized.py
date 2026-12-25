"""VGGT's batch as fast as torch and OpenCV make it: the workers decode with OpenCV, cut each frame's box about the
principal point and resize it once, to uint8 images and 16-bit depth; the colour changes run on the GPU over whole
batches, and so do the 3D points. The steps' frame counts and shapes, the boxes and the colours are drawn as upstream
draws them, but for the box's size (README.md)."""
import importlib.util
import os
import random

import numpy as np
import reference
import torch

import prepare

_spec = importlib.util.spec_from_file_location(
    "dino_colours", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ssl_dinov2", "reference_optimized.py"))
AREA = (0.5, 0.97)  # the box's share of the largest one that fits


class Steps:
    """One (scene, frames, height) per sample; every sample of a step has the same frames and height."""

    def __init__(self, scenes):
        self.scenes = scenes

    def __iter__(self):
        while True:
            n = random.randint(*reference.FRAMES)
            aspect = round(random.uniform(*reference.ASPECTS), 2)
            h = int(reference.WIDTH * aspect) // reference.PATCH * reference.PATCH
            yield [(random.randrange(self.scenes), n, h) for _ in range(reference.MAX_IMAGES // n)]


class Scenes(torch.utils.data.Dataset):
    def __init__(self, folder):
        self.scenes = [(d, *prepare.cameras(d)) for d in (os.path.join(folder, s) for s in sorted(os.listdir(folder)))]
        # (upstream sorts each map for its percentile when it reads it; prepare.py does that once)
        self.far = {}

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, at):
        import cv2

        cv2.setNumThreads(1)
        scene, n, h = at
        w = reference.WIDTH
        path, frames, extrinsics, K = self.scenes[scene]
        images, depths = np.empty((n, h, w, 3), np.uint8), np.empty((n, h, w), np.uint16)
        ids = np.random.choice(len(frames), n)
        Ks, far = np.tile(K.astype(np.float32), (n, 1, 1)), np.empty(n, np.float32)
        for j, i in enumerate(ids):
            name = f"{frames[i]:05d}.png"
            image = cv2.imread(os.path.join(path, "rgb", name), cv2.IMREAD_COLOR_RGB)
            depth = cv2.imread(os.path.join(path, "depth", name), cv2.IMREAD_UNCHANGED)
            key = (scene, i)
            if key not in self.far:
                self.far[key] = np.percentile(depth, 98)
            far[j] = self.far[key]
            H, W = depth.shape
            cx, cy = K[0, 2] + 0.5, K[1, 2] + 0.5
            k = min(W / w, H / h) * np.sqrt(np.random.uniform(*AREA))
            k = min(k, 2 * min(cx, W - cx) / w, 2 * min(cy, H - cy) / h)
            x, y = cx - k * w / 2, cy - k * h / 2
            # Output pixel u reads the source at x + (u + 0.5) k - 0.5.
            M = np.array([[k, 0, x + 0.5 * k - 0.5], [0, k, y + 0.5 * k - 0.5]])
            flags = cv2.WARP_INVERSE_MAP
            cv2.warpAffine(image, M, (w, h), images[j], cv2.INTER_CUBIC | flags, cv2.BORDER_REPLICATE)
            depths[j] = cv2.warpAffine(depth, M, (w, h), flags=cv2.INTER_NEAREST | flags)
            Ks[j, 0, 0], Ks[j, 1, 1] = K[0, 0] / k, K[1, 1] / k
            Ks[j, 0, 2], Ks[j, 1, 2] = (cx - x) / k - 0.5, (cy - y) / k - 0.5
        return images, depths, Ks, extrinsics[ids].astype(np.float32), far


def collate(samples):
    return [torch.from_numpy(np.stack(x)) for x in zip(*samples)]


class Colours:
    """ColorJitter(0.5, 0.5, 0.5, 0.1) with probability 0.9 and greyscale with 0.05: for a scene as a whole in 70% of
    scenes, else frame by frame."""

    def __init__(self):
        self.dino = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(self.dino)

    def __call__(self, x):  # uint8 [B, N, H, W, 3] on the GPU
        B, N = x.shape[:2]
        whole = torch.rand(B, 1) < 0.7

        def per_image(draw):
            y = draw(B, N)
            return torch.where(whole.view(B, 1, *[1] * (y.ndim - 2)), y[:, :1], y).flatten(0, 1)

        order = per_image(lambda *s: torch.rand(*s, 4)).argsort(1)
        factors = per_image(lambda *s: torch.rand(*s, 4)) * torch.tensor([1, 1, 1, 0.2]) + torch.tensor([0.5, 0.5, 0.5, -0.1])
        on = (per_image(torch.rand) < 0.9).nonzero().flatten()
        grey = (per_image(torch.rand) < 0.05).nonzero().flatten()
        x = x.flatten(0, 1).permute(0, 3, 1, 2).float().div_(255)
        if len(on):
            at = on.to(x.device, non_blocking=True)
            x.index_copy_(0, at, self.dino.jitter(x[at], order[on], factors[on]))
        if len(grey):
            at = grey.to(x.device, non_blocking=True)
            x.index_copy_(0, at, self.dino.grey(x[at]).expand(-1, 3, -1, -1))
        return x.unflatten(0, (B, N))


def points(depth, far, K, E):
    """(depth in metres, camera points, world points, valid pixels)."""
    depth = depth.float()
    depth = depth.where(depth <= far[..., None, None], 0) / 1000
    h, w = depth.shape[-2:]
    v, u = torch.meshgrid(torch.arange(h, device=depth.device), torch.arange(w, device=depth.device), indexing="ij")
    x = (u - K[..., 0, 2, None, None]) * depth / K[..., 0, 0, None, None]
    y = (v - K[..., 1, 2, None, None]) * depth / K[..., 1, 1, None, None]
    camera = torch.stack([x, y, depth], -1)
    return depth, camera, (camera - E[..., None, None, :, 3]) @ E[..., None, :, :3], depth > 0


def loader(folder, workers, prefetch):
    """Yields upstream's tensors on the GPU, in the order of `reference.KEYS`."""
    ds = Scenes(folder)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=Steps(len(ds)), num_workers=workers, pin_memory=True,
                                     collate_fn=collate, prefetch_factor=prefetch,
                                     worker_init_fn=lambda _: np.random.seed(torch.initial_seed() % 2**32))
    colours = Colours()
    for batch in dl:
        images, depth, K, E, far = (x.cuda(non_blocking=True) for x in batch)
        depth, camera, world, valid = points(depth, far, K, E)
        yield colours(images), depth, K, E, camera, world, valid
