"""Gaussian landmark heatmaps as a stage ([`Pipeline.heatmaps`][forebay.Pipeline.heatmaps]).

Runs on the GPU after the geometric augmentation, reading the transformed points where they are.

```python
pipe = forebay.Pipeline(plan, forebay.Image(),
                        forebay.Tensor("lmk", role=forebay.Role.POINTS_INDEX, belongs_to="image"))
pipe.transform(forebay.HFlip(0.5, pairs=FLIP), forebay.RandomAffine(...)).heatmaps(
    forebay.Heatmaps(sigma=1.5, stride=4)
)
# batch["heatmap"]: float32 [B, K, H / 4, W / 4], from "lmk" (pixel indices, per Role.POINTS_INDEX)
```

Per point a Gaussian `exp(-q / 2)` of `sigma` (input pixels) drawn on the full-resolution grid
within `radius` sigmas, then bilinearly downsampled by `stride` (`F.interpolate`,
`align_corners=False`): the HRNet / STAR / RwSa encoder. `snap=True` reproduces their
integer-snapped windows exactly (the peak at an integer pixel, sub-pixel position dropped); the
default centres each Gaussian on its point.

`contours` (`(closed, point indices)` lists, e.g. a face's jaw, brows, eyes, lips): each point on
one is stretched along the curve's local tangent (through its neighbours) to `max(sigma, along x
the mean spacing to its neighbours)`, so adjacent points merge into a ridge that traces the
contour; `along` 0 keeps them isotropic.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from forebay._checks import fields, not_negative, one_or_more, positive
from forebay._once import once
from forebay._typing import Array, Batch, I32
from forebay.options import Coords, DType

if TYPE_CHECKING:
    import torch

    from forebay import _forebay
    from forebay import kernel as K
    from forebay.kernel import KernelStage


@dataclass(frozen=True)
class Heatmaps:
    """Render landmark points as Gaussian heatmaps, as HRNet, STAR and RwSa train with.

    The stage reads the points that follow `image` (the one follower of `Role.POINTS` or
    `Role.POINTS_INDEX`), float32 `[B, K, 2]` after the geometric ops, in the coordinates their role
    says, and writes float32 heatmaps of shape `[B, K, H / stride, W / stride]` to `key`, where
    `(H, W)` is the size of the `image` column.

    Args:
        sigma: The Gaussian's standard deviation, in input pixels.
        stride: The heatmap's downsampling relative to the image. The image's size must be a
            multiple of it.
        radius: The extent of each Gaussian, in standard deviations.
        along: The stretch along contours. A point on a contour gets a standard deviation of
            `max(sigma, along x the mean spacing to its contour neighbours)` along the contour's
            local tangent. 0 keeps every Gaussian isotropic.
        contours: `(closed, point indices)` pairs, such as a face's jaw, brows, eyes and lips. A
            point belongs to at most one contour.
        snap: Reproduce HRNet's and STAR's integer-snapped windows exactly, with the peak at an
            integer pixel and the sub-pixel position dropped. With `False`, each Gaussian is centred
            on its point. Points on a contour with `along > 0` are never snapped.
        image: The image whose points are drawn, and whose last two dimensions give the image's
            `(H, W)`.
        key: The batch key the heatmaps are written to.

    Raises:
        ValueError: `sigma` or `radius` is not positive, `stride` is below 1, or `along` is
            negative.
    """

    sigma: float = 1.5
    stride: int = 4
    radius: float = 3.0
    along: float = 0.0
    contours: tuple[tuple[bool, tuple[int, ...]], ...] = ()
    snap: bool = False
    image: str = "image"
    key: str = "heatmap"

    def __post_init__(self) -> None:
        fields(positive, self, "sigma radius")
        fields(one_or_more, self, "stride")
        fields(not_negative, self, "along")
        object.__setattr__(
            self, "contours", tuple((bool(c), tuple(int(i) for i in ix)) for c, ix in self.contours)
        )


def _neighbours(hm: Heatmaps, k: int) -> I32:
    """Per point (previous, next) contour neighbour, -1 none: int32 [k, 2]."""
    t = np.full((k, 2), -1, np.int32)
    for closed, ix in hm.contours:
        n = len(ix)
        for j, i in enumerate(ix):
            if i >= k:
                raise ValueError(f"Heatmaps: contour index {i} out of range for {k} points")
            if (t[i] != -1).any():
                raise ValueError(f"Heatmaps: point {i} is on two contours")
            if n > 1 and (j > 0 or closed):
                t[i, 0] = ix[(j - 1) % n]
            if n > 1 and (j + 1 < n or closed):
                t[i, 1] = ix[(j + 1) % n]
    return t


#: Kernel block size of the heatmap kernel.
BLOCK = 256


def kernel(
    hm: Heatmaps,
    k: int,
    h: int,
    w: int,
    column: str = "pts",
    key: str = "heatmap",
    coords: Coords = Coords.INDEX,
) -> K.Kernel:
    """Build the heatmaps of `column` as a `forebay.kernel.Kernel` declaration.

    Same interface as user kernels; prebuilt into the wheel.

    Args:
        hm: The Heatmaps spec.
        k: Number of points per sample.
        h: Image height in pixels.
        w: Image width in pixels.
        column: Name of the float32 `[..., k, 2]` points column.
        key: Name of the heatmap column.
        coords: The [`forebay.Coords`][forebay.Coords] of the points: with `INDEX`, an integer is a
            pixel centre; with `CONTINUOUS`, pixel centres are at +0.5. A pipeline takes it from the
            points' role.

    Returns:
        The heatmap kernel.

    Raises:
        ValueError: A contour index out of range for `k` points, or a point on two contours.
    """
    from forebay import kernel as K

    s = int(hm.stride)
    oh, ow = h // s, w // s
    return K.Kernel(
        "forebay.kernels.heatmap:heatmap_gaussian",
        args={
            "pts": K.In(column),
            "nbr": _neighbours(hm, k),
            "out": K.Out(key, DType.FLOAT32, (K.dims(column, 0, -1), oh, ow)),
            "K": k,
            "H": h,
            "W": w,
            "OH": oh,
            "OW": ow,
            "sigma": float(hm.sigma),
            "radius": float(hm.radius),
            "along": float(hm.along),
            "snap": int(bool(hm.snap)),
            "shift": 0.0 if coords is Coords.INDEX else 0.5,
        },
        grid=(K.numel(column) // 2, -(-(oh * ow) // BLOCK)),
        constexprs={"BLOCK": BLOCK},
        num_warps=4,
        name="heatmap_gaussian",
        variants=({column: DType.FLOAT32},),
    )


def declarations() -> list[K.Kernel]:
    """Return this module's built-in kernel declarations (`forebay.kernels.aot` prebuilds them)."""
    return [kernel(Heatmaps(), 1, 4, 4)]


_STAGES: dict[tuple[Heatmaps, int, int, int, Coords], KernelStage] = {}
_CPU_EXECS: dict[tuple[Heatmaps, int, int, int, Coords], _forebay.CpuHeatmapExec] = {}


def apply(points: Array, hm: Heatmaps, h: int, w: int, coords: Coords = Coords.INDEX) -> Array:
    """Render the heatmaps of `points`.

    On CUDA, one Triton kernel is launched from Rust through `forebay.kernel`. For host arrays, such
    as NumPy or CPU PyTorch, the kernel's arithmetic runs in Rust on the CPU, in
    `forebay._forebay.CpuHeatmapExec`. `apply_reference` is a PyTorch implementation to test
    against.

    Args:
        points: float32 points `[..., K, 2]`.
        hm: The `Heatmaps` spec.
        h: The image height, in pixels.
        w: The image width, in pixels.
        coords: The [`forebay.Coords`][forebay.Coords] of the points: with `INDEX`, an integer is a
            pixel centre; with `CONTINUOUS`, pixel centres are at +0.5. A pipeline takes it from the
            points' role.

    Returns:
        float32 heatmaps `[..., K, h / stride, w / stride]`.

    Raises:
        ValueError: On the GPU, the points are not float32 `[..., K, 2]`, or the image size is not a
            multiple of `stride`.
    """
    from forebay import _forebay
    from forebay._arrays import cuda_device, dtype_name, host_input, is_host, wrap_like
    from forebay.host import stage_pool

    host = cuda_device(points) is None
    if host and not (is_host(points) and hasattr(_forebay, "CpuHeatmapExec")):
        return apply_reference(points, hm, h, w, coords)
    shape = tuple(points.shape)
    if len(shape) < 2 or shape[-1] != 2 or dtype_name(points.dtype) != "float32":
        raise ValueError(
            f"Heatmaps: points float32 [..., K, 2], got {dtype_name(points.dtype)} {list(shape)}"
        )
    s = int(hm.stride)
    if h <= 0 or w <= 0 or h % s or w % s:
        raise ValueError(f"Heatmaps: image {h} x {w} is not a multiple of stride {s}")
    coords = Coords.of(coords, "heatmap.apply(coords=)")
    key = (hm, shape[-2], int(h), int(w), coords)
    if host:
        cx = once(
            _CPU_EXECS,
            key,
            lambda: _forebay.CpuHeatmapExec(
                [(int(a), int(b)) for a, b in _neighbours(hm, shape[-2])],
                (int(h), int(w)),
                (int(h) // s, int(w) // s),
                float(hm.sigma),
                float(hm.radius),
                float(hm.along),
                bool(hm.snap),
                0.0 if coords is Coords.INDEX else 0.5,
            ),
        )
        return wrap_like(cx.run(host_input(points), pool=stage_pool()), points)
    from forebay.kernel import KernelStage

    st = once(
        _STAGES, key, lambda: KernelStage([kernel(hm, shape[-2], int(h), int(w), coords=coords)])
    )
    return st({"pts": points})["heatmap"]


def apply_reference(
    points: Array, hm: Heatmaps, h: int, w: int, coords: Coords = Coords.INDEX
) -> torch.Tensor:
    """Make the heatmaps in torch: the full-resolution maps, then `F.interpolate`.

    Memory is `K x h x w` per sample: for tests and small batches.

    Args:
        points: Points `[..., K, 2]`.
        hm: The Heatmaps spec.
        h: Image height in pixels.
        w: Image width in pixels.
        coords: The [`forebay.Coords`][forebay.Coords] of the points: with `INDEX`, an integer is a
            pixel centre; with `CONTINUOUS`, pixel centres are at +0.5. A pipeline takes it from the
            points' role.

    Returns:
        float32 heatmaps `[..., K, h / stride, w / stride]`.
    """
    import math

    import torch
    import torch.nn.functional as F

    p = torch.as_tensor(points).float()
    lead, K = p.shape[:-2], p.shape[-2]
    p = p.reshape(-1, K, 2)
    if coords is Coords.CONTINUOUS:
        p = p - 0.5
    nb = torch.as_tensor(_neighbours(hm, K), dtype=torch.long, device=p.device)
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
    st = torch.where(
        aniso, torch.clamp(hm.along * L / seg.clamp(min=1), min=s), torch.full_like(L, s)
    )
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
    e: Callable[[torch.Tensor], torch.Tensor] = lambda v: v[..., None, None]  # noqa: E731
    dx, dy = X - e(g[..., 0]), Y - e(g[..., 1])
    full = torch.exp(-0.5 * (e(a) * dx * dx + 2 * e(b) * dx * dy + e(cc) * dy * dy)) * 255.0 / 255.0
    ok = (X >= e(lo[..., 0])) & (X < e(hi[..., 0])) & (Y >= e(lo[..., 1])) & (Y < e(hi[..., 1]))
    full = torch.where(ok, full, torch.zeros_like(full))
    out = F.interpolate(
        full, size=(h // hm.stride, w // hm.stride), mode="bilinear", align_corners=False
    )
    return out.reshape(*lead, K, h // hm.stride, w // hm.stride)


class HeatmapStage:
    """The map stage: `batch[out]` the heatmaps of `batch[column]` at `batch[image]`'s size.

    Args:
        hm: The Heatmaps spec.
        column: The points' key.
        coords: The points' coordinates (their role's).
    """

    def __init__(self, hm: Heatmaps, column: str, coords: Coords) -> None:
        self.hm, self.column, self.coords = hm, column, coords

    def writes(self) -> tuple[str, ...]:
        """The keys the stage adds to the batch: the heatmaps."""
        return (self.hm.key,)

    def _native(
        self,
        dtypes: dict[str, str],
        columns: Mapping[str, tuple[int | None, str | None]],
        size: tuple[int, int, int],
        device: int,
    ) -> _forebay.DeliveryStage:
        """The stage for a delivery thread (as `KernelStage._native`).

        `size` is the number of points per sample and the image's height and width."""
        from forebay.kernel import KernelStage

        k = kernel(self.hm, *size, column=self.column, key=self.hm.key, coords=self.coords)
        return KernelStage([k])._native(dtypes, columns, device, name=type(self).__name__)

    def __call__(self, batch: Batch) -> Batch:
        """Add the heatmaps to the batch.

        Args:
            batch: Column name to array; needs the points and image columns.

        Returns:
            A new batch with `batch[out]` set.
        """
        out = dict(batch)
        img = batch[self.hm.image]
        out[self.hm.key] = apply(
            batch[self.column], self.hm, img.shape[-2], img.shape[-1], self.coords
        )
        return out
