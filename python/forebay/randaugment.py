"""timm RandAugment on the GPU (`rand-m9-mstd0.5-inc1` and friends).

Applied to `uint8 [N, 3, H, W]` batches with PIL's arithmetic op by op (each op's result
rounded to uint8, as timm's PIL pipeline; geometric ops within one level of PIL's), draws keyed
by (the sample's draw key, op) like `forebay.augment`.

```python
pipe.transform(
    forebay.RandAugment(m=9, mstd=0.5),
    forebay.Normalize(MEAN, STD),
    forebay.RandomErasing(0.25),
)
```

Ops (timm _RAND_INCREASING_TRANSFORMS): AutoContrast, Equalize, Invert, Rotate,
PosterizeIncreasing, SolarizeIncreasing, SolarizeAdd, ColorIncreasing, ContrastIncreasing,
BrightnessIncreasing, SharpnessIncreasing, ShearX, ShearY, TranslateXRel, TranslateYRel. Per image:
`n` ops chosen uniformly with replacement; each applied with probability `p`; magnitude
N(m, mstd) clipped to [0, mmax]; signed ops negated with probability 1/2. Geometric ops are PIL
affine transforms (bilinear; timm picks bilinear or bicubic at random, forebay bilinear) with
`fill` outside the image (timm: the ImageNet mean).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from forebay._checks import fields, fraction, not_negative, one_or_more, positive
from forebay._typing import F64, I64, NDArray
from forebay.random import uniform

if TYPE_CHECKING:
    import numpy.typing as npt
    import torch

    from forebay import _forebay

#: The op names RandAugment draws from (timm's `_RAND_INCREASING_TRANSFORMS`).
NAMES = (
    "AutoContrast",
    "Equalize",
    "Invert",
    "Rotate",
    "PosterizeIncreasing",
    "SolarizeIncreasing",
    "SolarizeAdd",
    "ColorIncreasing",
    "ContrastIncreasing",
    "BrightnessIncreasing",
    "SharpnessIncreasing",
    "ShearX",
    "ShearY",
    "TranslateXRel",
    "TranslateYRel",
)
#: The ops that are PIL affine transforms (filled with `RandAugment.fill` outside the image).
GEOMETRIC: set[str] = {"Rotate", "ShearX", "ShearY", "TranslateXRel", "TranslateYRel"}
from forebay._forebay import DrawOp as _D  # noqa: E402

_OP = int(_D.RandAugment)


@dataclass(frozen=True)
class RandAugment:
    """Apply timm's RandAugment with its increasing-severity ops (`rand-m9-mstd0.5-inc1`).

    For each image, `n` ops are chosen uniformly, with replacement, from `ops`, and each is applied
    with probability `p`. An op's magnitude is drawn from `N(m, mstd)` and clipped to `[0, mmax]`;
    ops with a direction, such as rotation, are negated with probability 1/2. The geometric ops are
    PIL affine transforms with bilinear sampling, and pixels brought in from outside the image take
    `fill`. timm chooses bilinear or bicubic sampling at random; Forebay always uses bilinear.

    RandAugment works on uint8 images. Do not combine it with the geometric ops `RandomScale`,
    `RandomCrop`, `HFlip`, `VFlip` or `RandomAffine` in one chain: open the chain with
    `RandomResizedCrop` and `HFlip`, which run in the image decoder, as in
    `transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.RandAugment(), ...)`.

    Boxes, masks, points and the image's other targets follow its rotations, shears and
    translations by their [`Role`][forebay.Role], as they follow `RandomAffine`.

    Args:
        m: The mean magnitude, on a scale from 0 to `mmax`; `rand-m9` means 9.
        n: The number of ops (layers) applied to each image.
        mstd: The standard deviation of the magnitude. `inf` draws the magnitude uniformly from
            `[0, m]`, as timm's `mstd=inf` does.
        p: The probability of applying each chosen op.
        mmax: The largest magnitude, timm's `_LEVEL_DENOM` (10).
        ops: The names of the ops to choose from, a subset of `forebay.randaugment.NAMES`. The
            default is all 15 ops of timm's increasing set.
        fill: The RGB fill, from 0 to 255, for pixels that the geometric ops bring in from outside
            the image. timm uses the ImageNet mean, `(124, 116, 104)`.
        translate_pct: The largest translation of `TranslateXRel` and `TranslateYRel` at full
            magnitude, as a fraction of the image's size. timm uses 0.45.

    Raises:
        ValueError: `ops` is empty or holds a name that is not in `NAMES`, `p` is not from 0 to 1,
            `n` is below 1, or a magnitude is negative.
    """

    m: float = 9.0
    n: int = 2
    mstd: float = 0.5
    p: float = 0.5
    mmax: float = 10.0
    ops: tuple[str, ...] = NAMES
    fill: tuple[int, ...] = (124, 116, 104)
    translate_pct: float = 0.45

    def __post_init__(self) -> None:
        fields(fraction, self, "p")
        fields(one_or_more, self, "n")
        fields(not_negative, self, "m translate_pct")
        fields(positive, self, "mmax")
        # (inf: a uniform magnitude)
        if not self.mstd >= 0:
            raise ValueError(f"RandAugment(mstd=): 0 or more, not {self.mstd}")
        unknown = [op for op in self.ops if op not in NAMES]
        if unknown or not self.ops:
            raise ValueError(f"RandAugment(ops=): {unknown or 'empty'}: choose from {NAMES}")


def decisions(
    ra: RandAugment, draw_keys: Sequence[int] | NDArray
) -> tuple[I64, npt.NDArray[np.bool_], F64, F64]:
    """Draw, per sample and layer, the op choice and its magnitude.

    Args:
        ra: The RandAugment spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).

    Returns:
        `(chosen, applied, mags, sign)`, each `[n, L]`: the chosen op index (chosen even when not
        applied), applied (bool), the magnitude after the `N(m, mstd)` draw and clipping, and the
        sign (-1 / +1) for signed ops.
    """
    pos = np.asarray(draw_keys, np.int64)
    u: Callable[[int], F64] = lambda k: uniform(pos, _OP, k)  # noqa: E731
    L, n = ra.n, len(pos)
    chosen = np.zeros((n, L), np.int64)
    applied = np.zeros((n, L), bool)
    mags = np.zeros((n, L))
    sign = np.ones((n, L))
    for j in range(L):
        k = 8 * j
        chosen[:, j] = np.minimum((u(k) * len(ra.ops)).astype(np.int64), len(ra.ops) - 1)
        applied[:, j] = u(k + 1) <= ra.p
        mag = np.full(n, float(ra.m))
        if ra.mstd == float("inf"):
            mag = u(k + 2) * ra.m
        elif ra.mstd > 0:
            # Box-Muller.
            z = np.sqrt(-2 * np.log(np.maximum(u(k + 2), 1e-300))) * np.cos(2 * np.pi * u(k + 3))
            mag = ra.m + ra.mstd * z
        mags[:, j] = np.clip(mag, 0.0, ra.mmax)
        sign[:, j] = np.where(u(k + 4) > 0.5, -1.0, 1.0)
    return chosen, applied, mags, sign


def maps_reference(
    ra: RandAugment, draw_keys: Sequence[int] | NDArray, H: int, W: int
) -> tuple[F64, F64]:
    """Compose the layers' rotations, shears and translations in Python, for the targets.

    The reference that the maps made in Rust (`forebay_plan::augment`) are tested against.

    Args:
        ra: The RandAugment spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).
        H: The images' height, in pixels.
        W: The images' width, in pixels.

    Returns:
        `(whole, between)`: `[n, 3, 3]`, from the output to the input, and `[n, ra.n - 1, 3, 3]`,
        from the output to each image between two layers (the identity where there is none).
    """
    ops, args = draws_reference(ra, draw_keys)
    whole = np.tile(np.eye(3), (len(ops), 1, 1))
    between = np.tile(np.eye(3), (len(ops), ra.n - 1, 1, 1))
    for i in range(len(ops)):
        steps = []
        for oi, arg in zip(ops[i, ::-1], args[i, ::-1], strict=True):
            oi_i = int(oi)
            if oi_i >= 0 and ra.ops[oi_i] in GEOMETRIC:
                m = _geo_matrix(ra.ops[oi_i], float(arg), W, H)
                whole[i] = np.array([m[:3], m[3:], (0.0, 0.0, 1.0)]) @ whole[i]
                steps.append(whole[i].copy())
        for j, m3 in enumerate(steps[:-1]):
            between[i, j] = m3
    return whole, between


def _native_ra(ra: RandAugment) -> _forebay.RaSpec:
    """`ra` as forebay_plan::augment's spec (forebay._forebay.RaSpec, defined in Rust)."""
    from forebay import _forebay as F

    return F.RaSpec(
        ops=[getattr(F.RaOp, nm) for nm in ra.ops],
        n=int(ra.n),
        m=float(ra.m),
        mstd=float(ra.mstd),
        p=float(ra.p),
        mmax=float(ra.mmax),
        fill=[int(v) for v in ra.fill],
        translate_pct=float(ra.translate_pct),
    )


def draws(ra: RandAugment, draw_keys: Sequence[int] | NDArray) -> tuple[I64, F64]:
    """Draw, per sample and layer, the op to apply and its argument, in Rust.

    The argument is timm's `level_fn` of the drawn magnitude, signs included. Made by
    `forebay_plan::augment::randaugment_draws`; `draws_reference` is the same draws in Python.

    Args:
        ra: The RandAugment spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).

    Returns:
        `(ops, args)`: `ops` `[n, L]` int64, the index into `ra.ops` (-1: skipped); `args`
        `[n, L]` float64.
    """
    from forebay import _forebay

    pos = np.asarray(draw_keys, np.int64).reshape(-1)
    (bi, ba) = _forebay.randaugment_draws(_native_ra(ra), pos)
    return (
        np.frombuffer(bi[0], bi[1]).reshape(bi[2]).copy(),
        np.frombuffer(ba[0], ba[1]).reshape(ba[2]).copy(),
    )


def draws_reference(ra: RandAugment, draw_keys: Sequence[int] | NDArray) -> tuple[I64, F64]:
    """Draw the ops and arguments in Python (the oracle of [`draws`][forebay.randaugment.draws]).

    Args:
        ra: The RandAugment spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).

    Returns:
        `(ops, args)` as `draws`.
    """
    chosen, applied, mags, sign = decisions(ra, draw_keys)
    args = np.zeros(chosen.shape)
    for (i, j), oi in np.ndenumerate(chosen):
        name, s, lv = ra.ops[oi], float(sign[i, j]), float(mags[i, j]) / 10.0
        a: float
        if name == "Rotate":
            a = s * lv * 30.0
        elif name == "PosterizeIncreasing":
            a = 4 - int(lv * 4)
        elif name == "SolarizeIncreasing":
            a = 256 - min(256, int(lv * 256))
        elif name == "SolarizeAdd":
            a = min(128, int(lv * 110))
        elif name.endswith("Increasing") and name[:-10] in (
            "Color",
            "Contrast",
            "Brightness",
            "Sharpness",
        ):
            a = max(0.1, 1.0 + s * lv * 0.9)
        elif name in ("ShearX", "ShearY"):
            a = s * lv * 0.3
        elif name in ("TranslateXRel", "TranslateYRel"):
            a = s * lv * ra.translate_pct
        else:
            a = 0.0
        args[i, j] = a
    return np.where(applied, chosen, -1), args


# PIL arithmetic on uint8 tensors (the reference; one image [3, H, W] at a time).


def _gray(x: torch.Tensor) -> torch.Tensor:
    """PIL convert('L'): (19595 R + 38470 G + 7471 B + 0x8000) >> 16."""
    import torch

    x = x.to(torch.int64)
    return (x[0] * 19595 + x[1] * 38470 + x[2] * 7471 + 0x8000) >> 16


def _blend(a: torch.Tensor, b: torch.Tensor, f: float | torch.Tensor) -> torch.Tensor:
    """PIL Image.blend(a, b, f): a + f (b - a) in float, truncated, clipped (CLIP8((int)v))."""
    import torch

    v = a.float() + f * (b.float() - a.float())
    return v.trunc().clamp(0, 255).to(torch.uint8)


def _lut(x: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Apply `lut` [3, 256] per channel."""
    import torch

    return torch.stack([lut[c][x[c].long()] for c in range(3)]).to(torch.uint8)


def pil_op(
    x: torch.Tensor, name: str, arg: float, fill: Sequence[float] = (124, 116, 104)
) -> torch.Tensor:
    """Apply one timm op to one `uint8 [3, H, W]` image (torch, any device), with PIL semantics.

    Args:
        x: The image.
        name: Op name, one of `NAMES`.
        arg: The op's argument as made by [`draws`][forebay.randaugment.draws] (degrees, shear,
            fraction, bits, threshold or blend factor, by op).
        fill: RGB fill for geometric ops.

    Returns:
        The transformed `uint8 [3, H, W]` image.

    Raises:
        ValueError: Unknown op name.
    """
    import torch

    dev = x.device
    if name == "Invert":
        return 255 - x
    if name == "PosterizeIncreasing":
        bits = int(arg)
        if bits >= 8:
            return x
        return x & (~((1 << (8 - bits)) - 1) & 0xFF)
    if name == "SolarizeIncreasing":
        return torch.where(x >= int(arg), 255 - x, x)
    if name == "SolarizeAdd":
        return torch.where(
            x < 128, (x.to(torch.int32) + int(arg)).clamp(max=255), x.to(torch.int32)
        ).to(torch.uint8)
    if name == "BrightnessIncreasing":
        return _blend(torch.zeros_like(x), x, arg)
    if name == "ColorIncreasing":
        g = _gray(x).to(torch.uint8)
        return _blend(g.expand(3, -1, -1), x, arg)
    if name == "ContrastIncreasing":
        g = _gray(x)
        mean = int(g.double().mean().item() + 0.5)
        return _blend(torch.full_like(x, mean), x, arg)
    if name == "SharpnessIncreasing":
        k = torch.tensor([[1, 1, 1], [1, 5, 1], [1, 1, 1]], dtype=torch.float32, device=dev)
        xf = x.float()[:, None]
        # [3, 1, H-2, W-2].
        sm = torch.nn.functional.conv2d(xf, k[None, None]) / 13.0
        deg = x.clone()
        deg[:, 1:-1, 1:-1] = (sm[:, 0] + 0.5).floor().clamp(0, 255).to(torch.uint8)
        return _blend(deg, x, arg)
    if name == "AutoContrast":
        lut = torch.arange(256, device=dev).repeat(3, 1)
        for c in range(3):
            h = torch.bincount(x[c].reshape(-1).long(), minlength=256)
            nz = torch.nonzero(h).reshape(-1)
            lo, hi = int(nz[0]), int(nz[-1])
            if hi <= lo:
                continue
            scale = 255.0 / (hi - lo)
            offset = -lo * scale
            v = (torch.arange(256, device=dev).double() * scale + offset).trunc().clamp(0, 255)
            lut[c] = v.long()
        return _lut(x, lut)
    if name == "Equalize":
        lut = torch.arange(256, device=dev).repeat(3, 1)
        for c in range(3):
            h = torch.bincount(x[c].reshape(-1).long(), minlength=256)
            nz = h[h > 0]
            if len(nz) <= 1:
                continue
            step = (int(h.sum()) - int(nz[-1])) // 255
            if not step:
                continue
            n = step // 2
            # Sum of h[:i].
            cum = torch.cumsum(h, 0) - h
            lut[c] = ((n + cum) // step).clamp(max=255)
        return _lut(x, lut)
    if name in GEOMETRIC:
        return pil_affine(x, _geo_matrix(name, arg, x.shape[2], x.shape[1]), fill)
    raise ValueError(f"RandAugment: unknown op {name!r}")


def _geo_matrix(
    name: str, arg: float, w: int, h: int
) -> tuple[float, float, float, float, float, float]:
    """PIL's (a, b, c, d, e, f): output (x, y) -> input (a x + b y + c, d x + e y + f)."""
    if name == "ShearX":
        return (1.0, arg, 0.0, 0.0, 1.0, 0.0)
    if name == "ShearY":
        return (1.0, 0.0, 0.0, arg, 1.0, 0.0)
    if name == "TranslateXRel":
        return (1.0, 0.0, arg * w, 0.0, 1.0, 0.0)
    if name == "TranslateYRel":
        return (1.0, 0.0, 0.0, 0.0, 1.0, arg * h)
    # Rotate (PIL Image.rotate, about the centre, counter-clockwise degrees).
    ang = -math.radians(arg)
    m = [
        round(math.cos(ang), 15),
        round(math.sin(ang), 15),
        0.0,
        round(-math.sin(ang), 15),
        round(math.cos(ang), 15),
        0.0,
    ]
    cx, cy = w / 2.0, h / 2.0
    m[2] = m[0] * -cx + m[1] * -cy + cx
    m[5] = m[3] * -cx + m[4] * -cy + cy
    return (m[0], m[1], m[2], m[3], m[4], m[5])


def pil_affine(x: torch.Tensor, m: Sequence[float], fill: Sequence[float]) -> torch.Tensor:
    """Apply `PIL.Image.transform(AFFINE, m, BILINEAR, fillcolor)` to a `uint8 [3, H, W]` image.

    The matrix is taken at pixel centres, bilinear taps are clamped to the edge, `fill` is used
    where the sample point leaves `[-0.5, size - 0.5)`, and the result is truncated to uint8
    (measured against Pillow 13: equal, or 1 level on <= 0.15% of pixels).

    Args:
        x: The image.
        m: PIL's `(a, b, c, d, e, f)`: output `(x, y)` maps to input
            `(a x + b y + c, d x + e y + f)`.
        fill: RGB fill.

    Returns:
        The transformed `uint8 [3, H, W]` image.
    """
    import torch

    _, H, W = x.shape
    dev = x.device
    yy, xx = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float64) + 0.5,
        torch.arange(W, device=dev, dtype=torch.float64) + 0.5,
        indexing="ij",
    )
    a, b, c, d, e, f = m
    sx = a * xx + b * yy + c - 0.5
    sy = d * xx + e * yy + f - 0.5
    x0, y0 = torch.floor(sx), torch.floor(sy)
    fx, fy = sx - x0, sy - y0
    x0, y0 = x0.long(), y0.long()
    xf = x.double()
    fl = torch.as_tensor(fill, device=dev, dtype=torch.float64)[:, None, None]

    def tap(yi: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return xf[:, yi.clamp(0, H - 1), xi.clamp(0, W - 1)]

    v00, v01 = tap(y0, x0), tap(y0, x0 + 1)
    v10, v11 = tap(y0 + 1, x0), tap(y0 + 1, x0 + 1)
    out = (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy
    inside = (sx >= -0.5) & (sx < W - 0.5) & (sy >= -0.5) & (sy < H - 0.5)
    out = torch.where(inside[None], out, fl)
    return out.trunc().clamp(0, 255).to(torch.uint8)


# Batched (the pipeline path): per layer, the images of each op together.


def _hist(x: torch.Tensor) -> torch.Tensor:
    """Per image and channel 256-bin histograms [n, 3, 256] (int64)."""
    import torch

    n = x.shape[0]
    h = torch.zeros(n, 3, 256, dtype=torch.int64, device=x.device)
    return h.scatter_add_(
        2,
        x.reshape(n, 3, -1).long(),
        torch.ones(1, 1, 1, dtype=torch.int64, device=x.device).expand(n, 3, x[0, 0].numel()),
    )


def _gray_b(x: torch.Tensor) -> torch.Tensor:
    import torch

    x = x.to(torch.int64)
    return (x[:, 0] * 19595 + x[:, 1] * 38470 + x[:, 2] * 7471 + 0x8000) >> 16


def _blend_b(a: torch.Tensor, b: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    import torch

    f = f.to(torch.float32)[:, None, None, None]
    return (a.float() + f * (b.float() - a.float())).trunc().clamp(0, 255).to(torch.uint8)


def _lut_b(x: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Apply `lut` [n, 3, 256] per image and channel."""
    import torch

    n = x.shape[0]
    return torch.gather(lut, 2, x.reshape(n, 3, -1).long()).reshape(x.shape).to(torch.uint8)


def _affine_b(x: torch.Tensor, m: torch.Tensor, fill: Sequence[float]) -> torch.Tensor:
    """pil_affine for a batch; m [n, 6] float64."""
    import torch

    n, _, H, W = x.shape
    dev = x.device
    yy, xx = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float64) + 0.5,
        torch.arange(W, device=dev, dtype=torch.float64) + 0.5,
        indexing="ij",
    )
    M = m[:, :, None, None]
    sx = M[:, 0] * xx + M[:, 1] * yy + M[:, 2] - 0.5
    sy = M[:, 3] * xx + M[:, 4] * yy + M[:, 5] - 0.5
    x0f, y0f = torch.floor(sx), torch.floor(sy)
    # float64 like pil_affine: a following Solarize / Equalize amplifies a 1-level difference.
    fx, fy = (sx - x0f)[:, None], (sy - y0f)[:, None]
    x0, y0 = x0f.long(), y0f.long()
    flat = x.reshape(n, 3, H * W).double()

    def tap(yi: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        k = (yi.clamp(0, H - 1) * W + xi.clamp(0, W - 1)).reshape(n, 1, -1).expand(n, 3, -1)
        return torch.gather(flat, 2, k).reshape(n, 3, H, W)

    out = (tap(y0, x0) * (1 - fx) + tap(y0, x0 + 1) * fx) * (1 - fy) + (
        tap(y0 + 1, x0) * (1 - fx) + tap(y0 + 1, x0 + 1) * fx
    ) * fy
    inside = ((sx >= -0.5) & (sx < W - 0.5) & (sy >= -0.5) & (sy < H - 0.5))[:, None]
    fl = torch.as_tensor(fill, device=dev, dtype=torch.float64)[None, :, None, None]
    return torch.where(inside, out, fl).trunc().clamp(0, 255).to(torch.uint8)


def _op_b(x: torch.Tensor, name: str, a: torch.Tensor, fill: Sequence[float]) -> torch.Tensor:
    """One op on images x [k, 3, H, W] with per-image args a [k] (float64 tensor)."""
    import torch

    dev = x.device
    k = x.shape[0]
    if name == "Invert":
        return 255 - x
    if name == "PosterizeIncreasing":
        bits = a.long().clamp(max=8)
        mask = (~((1 << (8 - bits)) - 1) & 0xFF).to(torch.uint8)
        return x & mask[:, None, None, None]
    if name == "SolarizeIncreasing":
        t = a.long()[:, None, None, None]
        return torch.where(x.long() >= t, 255 - x, x)
    if name == "SolarizeAdd":
        ad = a.long()[:, None, None, None]
        return torch.where(x < 128, (x.long() + ad).clamp(max=255), x.long()).to(torch.uint8)
    if name == "BrightnessIncreasing":
        return _blend_b(torch.zeros_like(x), x, a)
    if name == "ColorIncreasing":
        g = _gray_b(x).to(torch.uint8)[:, None].expand(-1, 3, -1, -1)
        return _blend_b(g, x, a)
    if name == "ContrastIncreasing":
        mean = (_gray_b(x).double().mean(dim=(1, 2)) + 0.5).floor().to(torch.uint8)
        return _blend_b(mean[:, None, None, None].expand_as(x), x, a)
    if name == "SharpnessIncreasing":
        kern = torch.tensor([[1, 1, 1], [1, 5, 1], [1, 1, 1]], dtype=torch.float32, device=dev)
        sm = (
            torch.nn.functional.conv2d(x.float().reshape(k * 3, 1, *x.shape[2:]), kern[None, None])
            / 13.0
        )
        deg = x.clone()
        deg[:, :, 1:-1, 1:-1] = (
            (sm.reshape(k, 3, *sm.shape[2:]) + 0.5).floor().clamp(0, 255).to(torch.uint8)
        )
        return _blend_b(deg, x, a)
    if name == "AutoContrast":
        h = _hist(x)
        v = torch.arange(256, device=dev)
        nz = h > 0
        lo = torch.where(nz, v, 256).min(2).values
        hi = torch.where(nz, v, -1).max(2).values
        scale = 255.0 / (hi - lo).clamp(min=1).double()
        # PIL: v * scale + offset, in this order.
        offset = -lo.double() * scale
        lut = (v.double()[None, None] * scale[..., None] + offset[..., None]).trunc().clamp(0, 255)
        lut = torch.where((hi > lo)[..., None], lut.long(), v[None, None].expand(k, 3, 256))
        return _lut_b(x, lut)
    if name == "Equalize":
        h = _hist(x)
        v = torch.arange(256, device=dev)
        last = torch.where(h > 0, v, -1).max(2).values
        step = (h.sum(2) - torch.gather(h, 2, last.clamp(min=0)[..., None])[..., 0]) // 255
        cum = torch.cumsum(h, 2) - h
        lut = ((step[..., None] // 2 + cum) // step.clamp(min=1)[..., None]).clamp(max=255)
        ok = (step > 0) & ((h > 0).sum(2) > 1)
        lut = torch.where(ok[..., None], lut, v[None, None].expand(k, 3, 256))
        return _lut_b(x, lut)
    if name in GEOMETRIC:
        W, H = x.shape[3], x.shape[2]
        m = torch.tensor(
            [_geo_matrix(name, float(v), W, H) for v in a.tolist()], dtype=torch.float64, device=dev
        )
        return _affine_b(x, m, fill)
    raise ValueError(f"RandAugment: unknown op {name!r}")


def apply_reference(
    x: torch.Tensor, ra: RandAugment, draw_keys: Sequence[int] | NDArray, frames: int = 1
) -> torch.Tensor:
    """Apply RandAugment in torch, PIL's arithmetic op by op.

    The augment stage runs it in Rust, inside `forebay._forebay.AugmentExec`.

    Args:
        x: `uint8 [N, 3, H, W]`, `N = len(draw_keys) x frames`.
        ra: The RandAugment spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).
        frames: Frames per sample (a clip's frames share its draws).

    Returns:
        The augmented `uint8 [N, 3, H, W]` batch.
    """
    import torch

    ops, args = draws_reference(ra, draw_keys)
    if frames > 1:
        ops, args = np.repeat(ops, frames, 0), np.repeat(args, frames, 0)
    y = x.contiguous().clone()
    for j in range(ops.shape[1]):
        for oi in np.unique(ops[:, j]):
            if oi < 0:
                continue
            idx = np.flatnonzero(ops[:, j] == oi)
            it = torch.as_tensor(idx, device=x.device)
            a = torch.as_tensor(args[idx, j], device=x.device, dtype=torch.float64)
            y[it] = _op_b(y[it], ra.ops[oi], a, ra.fill)
    return y
