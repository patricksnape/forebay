"""Optical flow training batches (W6): (img1, img2 float [B,3,h,w], flow float [B,2,h,w], valid [B,h,w]).

raft: SEA-RAFT's FlowDataset.fetch (frame_utils.read_gen: PIL for PNG, .flo via numpy) with RAFT's
    FlowAugmentor (core/utils/augmentor.py: photometric ColorJitter(0.4, 0.4, 0.4, 0.5/pi) applied to
    both frames or, with p 0.2, each separately; eraser p 0.5 of 1-2 boxes on img2; spatial
    p 0.8: scale 2^U(min, max) with stretch p 0.8 (2^U(-0.2, 0.2) per axis), cv2 INTER_LINEAR on
    images and flow (flow scaled); h flip p 0.5, v flip p 0.1; random crop) in DataLoader workers.
    Sintel stage: crop 368x768, scale (-0.2, 0.6), batch 6.
forebay_raw: the same pairs stored as raw tensors in Lance (img1, img2 uint8 [H,W,3], flow float32
    [H,W,2]; `python -m loadbench.convert_flow`), streamed by forebay's tensor lane into device
    batches, and the same augmentation done on the GPU in torch (timed as part of the loader).
"""

from __future__ import annotations

import math
import os
import random


def sintel_pairs(root, dstypes=("clean", "final")):
    """[(img1, img2, flow)] of MPI-Sintel training (scene order, as SEA-RAFT's MpiSintel)."""
    out = []
    for ds in dstypes:
        base = os.path.join(root, "training", ds)
        for scene in sorted(os.listdir(base)):
            frames = sorted(os.listdir(os.path.join(base, scene)))
            for i in range(len(frames) - 1):
                out.append((os.path.join(base, scene, frames[i]), os.path.join(base, scene, frames[i + 1]),
                            os.path.join(root, "training", "flow", scene, f"frame_{i + 1:04d}.flo")))
    return out


def read_flo(path):
    import numpy as np

    with open(path, "rb") as f:
        assert np.fromfile(f, np.float32, 1)[0] == 202021.25, path
        w, h = np.fromfile(f, np.int32, 2)
        return np.fromfile(f, np.float32, 2 * w * h).reshape(h, w, 2)


class FlowAugmentor:
    """RAFT core/utils/augmentor.py FlowAugmentor (dense flow), numpy / cv2 / PIL on the CPU."""

    def __init__(self, crop_size, min_scale=-0.2, max_scale=0.5, do_flip=True):
        from torchvision.transforms import ColorJitter

        self.crop_size, self.min_scale, self.max_scale, self.do_flip = crop_size, min_scale, max_scale, do_flip
        self.spatial_aug_prob, self.stretch_prob, self.max_stretch = 0.8, 0.8, 0.2
        self.h_flip_prob, self.v_flip_prob = 0.5, 0.1
        self.photo_aug = ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.5 / 3.14)
        self.asymmetric_color_aug_prob, self.eraser_aug_prob = 0.2, 0.5

    def color_transform(self, img1, img2):
        import numpy as np
        from PIL import Image

        if np.random.rand() < self.asymmetric_color_aug_prob:
            img1 = np.array(self.photo_aug(Image.fromarray(img1)), dtype=np.uint8)
            img2 = np.array(self.photo_aug(Image.fromarray(img2)), dtype=np.uint8)
        else:
            stack = np.concatenate([img1, img2], axis=0)
            stack = np.array(self.photo_aug(Image.fromarray(stack)), dtype=np.uint8)
            img1, img2 = np.split(stack, 2, axis=0)
        return img1, img2

    def eraser_transform(self, img1, img2, bounds=(50, 100)):
        import numpy as np

        ht, wd = img1.shape[:2]
        if np.random.rand() < self.eraser_aug_prob:
            mean_color = np.mean(img2.reshape(-1, 3), axis=0)
            for _ in range(np.random.randint(1, 3)):
                x0, y0 = np.random.randint(0, wd), np.random.randint(0, ht)
                dx, dy = np.random.randint(bounds[0], bounds[1]), np.random.randint(bounds[0], bounds[1])
                img2[y0:y0 + dy, x0:x0 + dx, :] = mean_color
        return img1, img2

    def spatial_transform(self, img1, img2, flow):
        import cv2
        import numpy as np

        ht, wd = img1.shape[:2]
        min_scale = max((self.crop_size[0] + 8) / float(ht), (self.crop_size[1] + 8) / float(wd))
        scale = 2 ** np.random.uniform(self.min_scale, self.max_scale)
        scale_x = scale_y = scale
        if np.random.rand() < self.stretch_prob:
            scale_x *= 2 ** np.random.uniform(-self.max_stretch, self.max_stretch)
            scale_y *= 2 ** np.random.uniform(-self.max_stretch, self.max_stretch)
        scale_x, scale_y = np.clip(scale_x, min_scale, None), np.clip(scale_y, min_scale, None)
        if np.random.rand() < self.spatial_aug_prob:
            img1 = cv2.resize(img1, None, fx=scale_x, fy=scale_y, interpolation=cv2.INTER_LINEAR)
            img2 = cv2.resize(img2, None, fx=scale_x, fy=scale_y, interpolation=cv2.INTER_LINEAR)
            flow = cv2.resize(flow, None, fx=scale_x, fy=scale_y, interpolation=cv2.INTER_LINEAR)
            flow = flow * [scale_x, scale_y]
        if self.do_flip:
            if np.random.rand() < self.h_flip_prob:
                img1, img2 = img1[:, ::-1], img2[:, ::-1]
                flow = flow[:, ::-1] * [-1.0, 1.0]
            if np.random.rand() < self.v_flip_prob:
                img1, img2 = img1[::-1, :], img2[::-1, :]
                flow = flow[::-1, :] * [1.0, -1.0]
        y0 = np.random.randint(0, img1.shape[0] - self.crop_size[0])
        x0 = np.random.randint(0, img1.shape[1] - self.crop_size[1])
        sl = (slice(y0, y0 + self.crop_size[0]), slice(x0, x0 + self.crop_size[1]))
        return img1[sl], img2[sl], flow[sl]

    def __call__(self, img1, img2, flow):
        import numpy as np

        img1, img2 = self.color_transform(img1, img2)
        img1, img2 = self.eraser_transform(img1, img2)
        img1, img2, flow = self.spatial_transform(img1, img2, flow)
        return (np.ascontiguousarray(img1), np.ascontiguousarray(img2), np.ascontiguousarray(flow))


def _raft_augmentor():
    """RAFT's own core/utils/augmentor.py (princeton-vl/RAFT, fetched to sota/raft), so the baseline
    runs the canonical code; the FlowAugmentor class above is the same algorithm, kept for reference."""
    import importlib.util

    path = os.path.expanduser("~/.cache/claude-scratch/sota/raft/augmentor.py")
    spec = importlib.util.spec_from_file_location("raft_augmentor", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.FlowAugmentor


class _Sintel:
    def __init__(self, root, crop, scale):
        self.pairs = sintel_pairs(root)
        self.aug = _raft_augmentor()(list(crop), *scale)
        self.seeded = False

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        import numpy as np
        import torch
        from PIL import Image

        if not self.seeded:
            wi = torch.utils.data.get_worker_info()
            if wi is not None:
                torch.manual_seed(wi.id), np.random.seed(wi.id), random.seed(wi.id)
            self.seeded = True
        a, b, f = self.pairs[i]
        img1 = np.array(Image.open(a)).astype(np.uint8)[..., :3]
        img2 = np.array(Image.open(b)).astype(np.uint8)[..., :3]
        flow = read_flo(f).astype(np.float32)
        img1, img2, flow = self.aug(img1, img2, flow)
        img1 = torch.from_numpy(img1).permute(2, 0, 1).float()
        img2 = torch.from_numpy(img2).permute(2, 0, 1).float()
        flow = torch.from_numpy(flow).permute(2, 0, 1).float()
        valid = (flow[0].abs() < 1000) & (flow[1].abs() < 1000)
        return img1, img2, flow, valid.float()


def raft(root: str, batch: int = 6, workers: int = 10, crop=(368, 768), scale=(-0.2, 0.6), prefetch: int = 2):
    import torch

    dl = torch.utils.data.DataLoader(_Sintel(root, tuple(crop), tuple(scale)), batch_size=batch, shuffle=True,
                                     num_workers=workers, pin_memory=True, drop_last=True, persistent_workers=True,
                                     prefetch_factor=prefetch)
    while True:
        for b in dl:
            yield b


# --- forebay: raw tensors through the tensor lane, RAFT's augmentation on the GPU.

def _jitter(x, g):
    """ColorJitter(0.4, 0.4, 0.4, 0.5/pi) on float [N,3,H,W] in [0, 255], one draw per image (random
    order of the four ops, as torchvision)."""
    import torchvision.transforms.v2.functional as TF

    x = x / 255.0
    for op in random.Random(int(g.integers(1 << 30))).sample(range(4), 4):
        if op == 0:
            x = TF.adjust_brightness(x, float(g.uniform(0.6, 1.4)))
        elif op == 1:
            x = TF.adjust_contrast(x, float(g.uniform(0.6, 1.4)))
        elif op == 2:
            x = TF.adjust_saturation(x, float(g.uniform(0.6, 1.4)))
        else:
            x = TF.adjust_hue(x, float(g.uniform(-0.5 / 3.14, 0.5 / 3.14)))
    return (x * 255.0).round_().clamp_(0, 255)


def gpu_augment(img1, img2, flow, g, crop=(368, 768), scale=(-0.2, 0.6)):
    """RAFT FlowAugmentor semantics on the GPU, per sample: uint8 [B,H,W,3] x2, float [B,H,W,2]."""
    import torch
    import torch.nn.functional as F

    outs = []
    for i in range(img1.shape[0]):
        a = img1[i].permute(2, 0, 1).float()
        b = img2[i].permute(2, 0, 1).float()
        f = flow[i].permute(2, 0, 1)
        if g.random() < 0.2:
            a, b = _jitter(a[None], g)[0], _jitter(b[None], g)[0]
        else:  # one draw for both frames
            ab = _jitter(torch.stack([a, b]), g)
            a, b = ab[0], ab[1]
        if g.random() < 0.5:
            mean = b.reshape(3, -1).mean(1)
            for _ in range(int(g.integers(1, 3))):
                x0, y0 = int(g.integers(0, b.shape[2])), int(g.integers(0, b.shape[1]))
                dx, dy = int(g.integers(50, 100)), int(g.integers(50, 100))
                b[:, y0:y0 + dy, x0:x0 + dx] = mean[:, None, None]
        ht, wd = a.shape[1:]
        min_s = max((crop[0] + 8) / ht, (crop[1] + 8) / wd)
        s = 2 ** g.uniform(*scale)
        sx = sy = s
        if g.random() < 0.8:
            sx *= 2 ** g.uniform(-0.2, 0.2)
            sy *= 2 ** g.uniform(-0.2, 0.2)
        sx, sy = max(sx, min_s), max(sy, min_s)
        if g.random() < 0.8:
            size = (int(round(ht * sy)), int(round(wd * sx)))
            ab = F.interpolate(torch.stack([a, b]), size=size, mode="bilinear", align_corners=False)
            a, b = ab[0], ab[1]
            f = F.interpolate(f[None], size=size, mode="bilinear", align_corners=False)[0]
            f = f * torch.tensor([sx, sy], device=f.device)[:, None, None]
        if g.random() < 0.5:
            a, b, f = a.flip(-1), b.flip(-1), f.flip(-1) * torch.tensor([-1.0, 1.0], device=f.device)[:, None, None]
        if g.random() < 0.1:
            a, b, f = a.flip(-2), b.flip(-2), f.flip(-2) * torch.tensor([1.0, -1.0], device=f.device)[:, None, None]
        y0 = int(g.integers(0, a.shape[1] - crop[0]))
        x0 = int(g.integers(0, a.shape[2] - crop[1]))
        sl = (slice(None), slice(y0, y0 + crop[0]), slice(x0, x0 + crop[1]))
        outs.append((a[sl], b[sl], f[sl]))
    a = torch.stack([o[0] for o in outs])
    b = torch.stack([o[1] for o in outs])
    f = torch.stack([o[2] for o in outs])
    valid = ((f[:, 0].abs() < 1000) & (f[:, 1].abs() < 1000)).float()
    return a, b, f, valid


def _hsv_hue_shift(x, h):
    """Hue rotation of float [N,3,H,W] in [0,1] by h[N] turns (torchvision adjust_hue semantics)."""
    import torch

    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    mx, mn = x.max(1).values, x.min(1).values
    d = mx - mn
    s = torch.where(mx > 0, d / mx.clamp_min(1e-12), torch.zeros_like(mx))
    dd = d.clamp_min(1e-12)
    hue = torch.where(mx == r, ((g - b) / dd) % 6, torch.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) / 6
    hue = torch.where(d > 0, hue, torch.zeros_like(hue))
    hue = (hue + h[:, None, None]) % 1.0
    v = mx
    i = torch.floor(hue * 6)
    f = hue * 6 - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i = i.long() % 6
    sel = lambda *c: torch.stack([c[k] for k in range(6)], 0).gather(0, i[None])[0]
    return torch.stack([sel(v, q, p, p, t, v), sel(t, v, v, q, p, p), sel(p, p, t, v, v, q)], 1)


def _jitter_params(n, g):
    """Per-image ColorJitter(0.4, 0.4, 0.4, 0.5/pi) draws: brightness, contrast, saturation, hue."""
    import numpy as np

    return np.stack([g.uniform(0.6, 1.4, n), g.uniform(0.6, 1.4, n), g.uniform(0.6, 1.4, n),
                     g.uniform(-0.5 / 3.14, 0.5 / 3.14, n)], 1)


def _jitter_batch(x, params, order):
    """Apply per-image jitter `params` [N,4] to float [N,3,H,W] in [0,255]. `order`: one op order for
    all images ([4]) or one per image ([N,4], as torchvision draws it per call)."""
    import numpy as np
    import torch

    dev = x.device
    P = torch.tensor(params, dtype=torch.float32, device=dev)
    order = np.asarray(order)
    x = x / 255.0

    def op(x, k):
        if k == 0:
            return (x * P[:, 0, None, None, None]).clamp(0, 1)
        if k == 1:
            m = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).mean((1, 2))[:, None, None, None]
            c = P[:, 1, None, None, None]
            return (c * x + (1 - c) * m).clamp(0, 1)
        if k == 2:
            gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]
            c = P[:, 2, None, None, None]
            return (c * x + (1 - c) * gray).clamp(0, 1)
        return _hsv_hue_shift(x, P[:, 3])

    if order.ndim == 1:
        for k in order:
            x = op(x, int(k))
    else:
        for stage in range(order.shape[1]):
            ks = order[:, stage]
            out = torch.empty_like(x)
            for k in np.unique(ks):
                sel = torch.from_numpy(np.nonzero(ks == k)[0]).to(dev)
                sub = x.index_select(0, sel)
                Pk = P
                P = P.index_select(0, sel)
                out.index_copy_(0, sel, op(sub, int(k)))
                P = Pk
            x = out
    return x * 255.0


def gpu_augment_batched(img1, img2, flow, g, crop=(368, 768), scale=(-0.2, 0.6), photo=True):
    """RAFT FlowAugmentor semantics, batched on the GPU: per-sample draws, one grid_sample for
    scale + stretch + flips + crop (bilinear, no antialias, as cv2 INTER_LINEAR then crop)."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    B, H, W = img1.shape[:3]
    dev = img1.device
    a = img1.permute(0, 3, 1, 2).float()
    b = img2.permute(0, 3, 1, 2).float()
    f = flow.permute(0, 3, 1, 2)
    # Photometric: one draw for both frames or, with p 0.2, a draw each (op order per batch).
    p1 = _jitter_params(B, g)
    p2 = np.where((g.random(B) < 0.2)[:, None], _jitter_params(B, g), p1)
    # A random op order per image (torchvision's ColorJitter); the symmetric draw shares img1's.
    o1 = np.stack([g.permutation(4) for _ in range(B)])
    o2 = np.where((p2 == p1).all(1, keepdims=True), o1, np.stack([g.permutation(4) for _ in range(B)]))
    if photo:
        ab = _jitter_batch(torch.cat([a, b]), np.concatenate([p1, p2]), np.concatenate([o1, o2]))
        a, b = ab[:B], ab[B:]
    # Eraser on img2: p 0.5, 1-2 boxes of 50-100 px filled with its mean colour.
    mean = b.mean((2, 3), keepdim=True)
    yy = torch.arange(H, device=dev)[None, :, None]
    xx = torch.arange(W, device=dev)[None, None, :]
    mask = torch.zeros(B, H, W, dtype=torch.bool, device=dev)
    for i in np.nonzero((g.random(B) < 0.5) & photo)[0]:
        for _ in range(int(g.integers(1, 3))):
            x0, y0 = int(g.integers(0, W)), int(g.integers(0, H))
            dx, dy = int(g.integers(50, 100)), int(g.integers(50, 100))
            mask[i, y0:y0 + dy, x0:x0 + dx] = True
    b = torch.where(mask[:, None], mean.expand_as(b), b)
    # Spatial: per-sample scale / stretch (applied with p 0.8), flips, crop -> one affine sample grid.
    min_s = max((crop[0] + 8) / H, (crop[1] + 8) / W)
    s = 2 ** g.uniform(scale[0], scale[1], B)
    st = g.random(B) < 0.8
    sx = np.where(st, s * 2 ** g.uniform(-0.2, 0.2, B), s)
    sy = np.where(st, s * 2 ** g.uniform(-0.2, 0.2, B), s)
    sx, sy = np.maximum(sx, min_s), np.maximum(sy, min_s)
    apply = g.random(B) < 0.8
    sx, sy = np.where(apply, sx, 1.0), np.where(apply, sy, 1.0)
    fx = np.where(g.random(B) < 0.5, -1.0, 1.0)
    fy = np.where(g.random(B) < 0.1, -1.0, 1.0)
    sh, sw = np.round(H * sy), np.round(W * sx)
    y0 = np.floor(g.random(B) * (sh - crop[0])).astype(np.int64)
    x0 = np.floor(g.random(B) * (sw - crop[1])).astype(np.int64)
    # Output pixel (u, v) of the crop -> scaled image pixel (x0 + u, y0 + v) -> source pixel.
    u = torch.arange(crop[1], device=dev, dtype=torch.float32)
    v = torch.arange(crop[0], device=dev, dtype=torch.float32)
    T = lambda z: torch.tensor(z, device=dev, dtype=torch.float32)
    px = (T(x0)[:, None] + u[None] + 0.5)  # in the scaled (pre-flip) image
    py = (T(y0)[:, None] + v[None] + 0.5)
    # Flipped scaled image: pixel p comes from sw - p.
    px = torch.where(T(fx)[:, None] < 0, T(sw)[:, None] - px, px)
    py = torch.where(T(fy)[:, None] < 0, T(sh)[:, None] - py, py)
    gx = (px / T(sw)[:, None]) * 2 - 1  # normalised source coords (align_corners=False)
    gy = (py / T(sh)[:, None]) * 2 - 1
    grid = torch.stack([gx[:, None, :].expand(B, crop[0], crop[1]), gy[:, :, None].expand(B, crop[0], crop[1])], -1)
    ab = F.grid_sample(torch.cat([a, b]), torch.cat([grid, grid]), mode="bilinear", align_corners=False)
    a, b = ab[:B].round_().clamp_(0, 255), ab[B:].round_().clamp_(0, 255)
    f = F.grid_sample(f, grid, mode="bilinear", align_corners=False)
    f = f * torch.stack([T(sx * fx), T(sy * fy)], 1)[:, :, None, None]
    valid = ((f[:, 0].abs() < 1000) & (f[:, 1].abs() < 1000)).float()
    return a, b, f, valid


def sintel_pipeline(uri: str, batch: int, format=None, decompress=None, endpoint: str | None = None):
    """convert_flow_png's dataset as 2-frame clips: one per consecutive frame pair of a scene (windows of 2 rows,
    one per row, within each pass and scene), each with its flow, read from the clean pass's row of that pair."""
    import forebay as fb

    ds = fb.Dataset(uri, endpoint=endpoint) if endpoint else fb.Dataset(uri)
    plan = fb.Plan(ds, global_batch_size=batch,
                   units=fb.Clips(frames=2, group="label", tile=fb.Tile(frames=2, stride=1)))
    image = fb.Image(format=format or fb.ImageFormat.AUTO, decompress=decompress or fb.Decompress.AUTO)
    return fb.Pipeline(plan, image, fb.Tensor("flow", rows=fb.RowAt("flow_row")))


def forebay_raw(uri: str, batch: int = 6, shape=(436, 1024), crop=(368, 768), scale=(-0.2, 0.6), batched: bool = True):
    import numpy as np
    import forebay as fb

    h, w = shape
    pipe = (fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=batch), fb.Tensor("img1", dtype=fb.DType.UINT8, shape=(h, w, 3)), fb.Tensor("img2", dtype=fb.DType.UINT8, shape=(h, w, 3)), fb.Tensor("flow", dtype=fb.DType.FLOAT32, shape=(h, w, 2))).to_torch("cuda:0"))
    g = np.random.default_rng(0)
    for _, b in pipe.steps():
        yield (gpu_augment_batched if batched else gpu_augment)(b["img1"], b["img2"], b["flow"], g, tuple(crop),
                                                                  tuple(scale))


def forebay_png(uri: str, batch: int = 6, crop=(368, 768), scale=(-0.2, 0.6), augment: bool = True,
                threads: int = 10, staging_mb: int = 96, format: str = "auto", aug: str = "triton",
                endpoint: str | None = None, lookahead: int | None = None,
                io_limit: int | None = None, decompress: str = "auto",
                use_map: bool = False):
    """Exact storage (convert_flow_png): every frame once as its original PNG, flow as byte-shuffled
    zstd (shared by Sintel's clean/final pairs); pairs are 2-frame clips through the image lane
    (PNG decode in the decode threads, flow decoded alongside), RAFT's augmentation on the GPU."""
    import numpy as np
    import forebay as fb

    pipe = (sintel_pipeline(uri, batch, fb.ImageFormat(format), fb.Decompress(decompress), endpoint)
            .transform(fb.Resize((436, 1024)))
            .to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=threads, lookahead=lookahead or None),
                                                 io=fb.tuning.IO(io_limit=io_limit or None),
                                                 image=fb.tuning.Image(staging_mb=staging_mb))))
    g = np.random.default_rng(0)
    if use_map and augment and aug == "triton":
        # The augmentation as a pipeline transform: batch k+1's runs on a side stream while the
        # consumer handles batch k.
        from .flow_triton import gpu_augment_triton

        def f(b):
            im = b["image"]
            return {"out": gpu_augment_triton(im[:, 0], im[:, 1], b["flow"], g, tuple(crop), tuple(scale),
                                              planar=True), "position": b["position"]}
        for _, b in pipe.map(f).steps():
            yield b["out"]
        return
    for _, b in pipe.steps():
        im = b["image"]
        if not augment:
            yield im[:, 0], im[:, 1], b["flow"]
            continue
        if aug == "triton":  # fused kernels (flow_triton.py): same draws and maths, ~13x faster
            from .flow_triton import gpu_augment_triton
            yield gpu_augment_triton(im[:, 0], im[:, 1], b["flow"], g, tuple(crop), tuple(scale), planar=True)
        else:
            yield gpu_augment_batched(im[:, 0].permute(0, 2, 3, 1), im[:, 1].permute(0, 2, 3, 1), b["flow"], g,
                                      tuple(crop), tuple(scale))
