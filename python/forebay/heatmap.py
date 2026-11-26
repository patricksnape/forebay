"""Gaussian landmark heatmaps as a pipeline stage (Pipeline.heatmaps), on the GPU after the
geometric augmentation, reading the transformed points where they are.

    pipe.augment(fb.HFlip(0.5, pairs=FLIP), fb.RandomAffine(...), targets={"lmk": "points_index"})
        .heatmaps(fb.Heatmaps(sigma=1.5, stride=4, coords="index"))
    # batch["heatmap"] float32 [B, K, H / 4, W / 4]

Per point a Gaussian exp(-q / 2) of `sigma` (input pixels) drawn on the full-resolution grid within
`radius` sigmas, then bilinearly downsampled by `stride` (F.interpolate, align_corners False): the
HRNet / STAR / RwSa encoder. snap=True reproduces their integer-snapped windows exactly (the peak at
an integer pixel, sub-pixel position dropped); the default centres each Gaussian on its point.

contours ((closed, point indices) lists, e.g. a face's jaw, brows, eyes, lips): each point on one is
stretched along the curve's local tangent (through its neighbours) to max(sigma, along x the mean
spacing to its neighbours), so adjacent points merge into a ridge that traces the contour; along 0
keeps them isotropic.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Heatmaps:
    sigma: float = 1.5
    stride: int = 4
    radius: float = 3.0
    along: float = 0.0
    contours: tuple = ()
    snap: bool = False
    coords: str = "index"
    column: str = "lmk"
    image: str = "image"
    out: str = "heatmap"

    def __post_init__(self):
        if self.coords not in ("index", "continuous"):
            raise ValueError("Heatmaps.coords: 'index' (pixel-index points) or 'continuous'")
        object.__setattr__(self, "contours", tuple((bool(c), tuple(int(i) for i in ix)) for c, ix in self.contours))


def _native(hm: Heatmaps):
    """`hm` as forebay_plan::augment's spec (forebay._forebay.HeatmapSpec, defined in Rust)."""
    from forebay import _forebay as F

    return F.HeatmapSpec(sigma=float(hm.sigma), radius=float(hm.radius), stride=int(hm.stride),
                         along=float(hm.along), snap=bool(hm.snap),
                         contours=[(c, list(ix)) for c, ix in hm.contours])


def _role(hm: Heatmaps):
    from forebay.geometric import _role

    return _role("points_index" if hm.coords == "index" else "points")


_EXECS: dict = {}


def _exec(hm: Heatmaps, device: int):
    """The Rust executor of `hm` (cached per spec and device), or None without CUDA."""
    from forebay import _forebay

    if not hasattr(_forebay, "HeatmapExec"):
        return None
    key = (hm, int(device))
    if key not in _EXECS:
        from forebay.kernels import ensure_compiled

        ensure_compiled(device)
        _EXECS[key] = _forebay.HeatmapExec(_native(hm), device=int(device))
    return _EXECS[key]


def apply(points, hm: Heatmaps, h: int, w: int):
    """float32 [..., K, h / stride, w / stride] heatmaps of `points` float32 [..., K, 2]. On CUDA it
    runs in Rust (forebay._forebay.HeatmapExec: one kernel); apply_reference is the torch one."""
    from forebay.arrays import cuda_device, wrap_like

    dev = cuda_device(points)
    ex = _exec(hm, dev) if dev is not None else None
    if ex is None:
        return apply_reference(points, hm, h, w)
    return wrap_like(ex.run(points, int(h), int(w), _role(hm)), points)


def apply_reference(points, hm: Heatmaps, h: int, w: int):
    """apply in torch: the full-resolution maps, then F.interpolate (memory K x h x w per sample:
    for tests and small batches)."""
    import math

    import torch
    import torch.nn.functional as F

    p = torch.as_tensor(points).float()
    lead, K = p.shape[:-2], p.shape[-2]
    p = p.reshape(-1, K, 2)
    if hm.coords == "continuous":
        p = p - 0.5
    nb = torch.full((K, 2), -1, dtype=torch.long)
    for closed, ix in hm.contours:
        n = len(ix)
        for j, i in enumerate(ix):
            if n > 1 and (j > 0 or closed):
                nb[i, 0] = ix[(j - 1) % n]
            if n > 1 and (j + 1 < n or closed):
                nb[i, 1] = ix[(j + 1) % n]
    nb = nb.to(p.device)
    c = torch.stack([p[..., 0].clamp(0, w - 1), p[..., 1].clamp(0, h - 1)], -1)
    ar = torch.arange(K, device=p.device)
    pi, ni = torch.where(nb[:, 0] >= 0, nb[:, 0], ar), torch.where(nb[:, 1] >= 0, nb[:, 1], ar)
    t = p[:, ni] - p[:, pi]
    seg = ((nb[:, 0] >= 0).float() + (nb[:, 1] >= 0).float())[None]
    L = t.norm(dim=-1)
    aniso = (hm.along > 0) & (seg > 0) & (L > 1e-6)
    Ls = torch.where(aniso, L, torch.ones_like(L))
    ux, uy = torch.where(aniso, t[..., 0] / Ls, 1.0), torch.where(aniso, t[..., 1] / Ls, 0.0)
    s = hm.sigma
    st = torch.where(aniso, torch.clamp(hm.along * L / seg.clamp(min=1), min=s), torch.full_like(L, s))
    it, inn = 1 / st**2, 1 / s**2
    a, b, cc = ux * ux * it + uy * uy * inn, ux * uy * (it - inn), uy * uy * it + ux * ux * inn
    ex = hm.radius * torch.sqrt(st**2 * ux**2 + s**2 * uy**2)
    ey = hm.radius * torch.sqrt(st**2 * uy**2 + s**2 * ux**2)
    sn = hm.snap & ~aniso
    R = hm.radius * s
    ul = torch.trunc(c - R)
    mid = math.floor((2 * R + 1) / 2)
    g = torch.where(sn[..., None], ul + mid, c)
    lo = torch.where(sn[..., None], ul, c - torch.stack([ex, ey], -1))
    hi = torch.where(sn[..., None], torch.trunc(c + R + 1), c + torch.stack([ex, ey], -1) + 1e-4)
    X = torch.arange(w, device=p.device, dtype=torch.float32).view(1, 1, 1, w)
    Y = torch.arange(h, device=p.device, dtype=torch.float32).view(1, 1, h, 1)
    e = lambda v: v[..., None, None]  # noqa: E731
    dx, dy = X - e(g[..., 0]), Y - e(g[..., 1])
    full = torch.exp(-0.5 * (e(a) * dx * dx + 2 * e(b) * dx * dy + e(cc) * dy * dy)) * 255.0 / 255.0
    ok = (X >= e(lo[..., 0])) & (X < e(hi[..., 0])) & (Y >= e(lo[..., 1])) & (Y < e(hi[..., 1]))
    full = torch.where(ok, full, torch.zeros_like(full))
    out = F.interpolate(full, size=(h // hm.stride, w // hm.stride), mode="bilinear", align_corners=False)
    return out.reshape(*lead, K, h // hm.stride, w // hm.stride)


class HeatmapStage:
    """The pipeline map stage: batch[out] the heatmaps of batch[column] for batch[image]'s size."""

    def __init__(self, hm: Heatmaps):
        self.hm = hm

    def __call__(self, batch):
        out = dict(batch)
        img = batch[self.hm.image]
        out[self.hm.out] = apply(batch[self.hm.column], self.hm, img.shape[-2], img.shape[-1])
        return out
