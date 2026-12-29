"""Typed joint geometric transforms on the GPU.

One draw per sample, applied consistently to every target column by its role (`forebay.kinds`):

- image: resampled (bilinear), stays uint8; mask: nearest; depth: bilinear, values kept;
- vector_field (optical flow, normals): resampled, then each component scaled by the resize and
  negated by a flip;
- points `[B, N, 2]` / boxes `[B, N, 4]` (x, y in source pixels; pixel `i` spans `[i, i + 1)`):
  mapped.

```python
pipe = (forebay.Pipeline(plan, forebay.Image("img1"), forebay.Image("img2"),
                         forebay.Tensor("flow", role=forebay.Role.VECTOR_FIELD, belongs_to="img1"))
        .transform(forebay.RandomScale((0.87, 1.52)), forebay.HFlip(0.5), forebay.VFlip(0.1),
                   forebay.RandomCrop((368, 768)), columns=["img1", "img2"]))
```

Draws are a pure function of (the sample's draw key, op), and the draw key holds the plan seed and
the sample's use (`forebay.random`): the same for any rank layout, thread count or resume.
RandomScale, HFlip, VFlip and RandomCrop follow RAFT's FlowAugmentor (a log-uniform scale with p
`p`, a per-axis stretch with p `stretch_p`, scaled size at least crop + margin, random crop; flips
after the resize, before the crop). Layouts: image engines give `[B, C, H, W]`; raw tensors
`[B, H, W, C]` (C = 2 for flow); masks / depth may be `[B, H, W]`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, overload

import numpy as np
import numpy.typing as npt

from forebay._checks import fields, fraction, not_negative, positive_span, span, zero_or_more
from forebay._forebay import DrawOp as _D
from forebay._once import once
from forebay._typing import F64, Array, Batch, DLPack, NDArray
from forebay._arrays import pinned_copy
from forebay.options import Coords, Dist, Role
from forebay.randaugment import RandAugment, _native_ra, maps_reference
from forebay.random import batch_draws, normal, salted, uniform
from forebay.keys import ImageKey, Meta, meta_of

if TYPE_CHECKING:
    import torch

    from forebay import _forebay
    from forebay._forebay import _DrawValue

#: The draws / maps of `params`: name -> numpy array, int or bool.
Params = dict[str, Any]


def to_device(
    a: npt.ArrayLike, dev: str | torch.device, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Convert numpy / Python values to a tensor on `dev` without blocking the host.

    Uses a pinned staging copy and a non-blocking copy (a plain `torch.as_tensor(..., device=cuda)`
    from pageable memory waits for the stream's queued work, which serialised the augment stages
    against the GPU).

    Args:
        a: Array-like to convert (made contiguous first).
        dev: Target device.
        dtype: Torch dtype to cast to; `None`: keep the array's dtype.

    Returns:
        The tensor on `dev`.
    """
    import torch

    t = torch.as_tensor(np.ascontiguousarray(a))
    if dtype is not None:
        t = t.to(dtype)
    dev = torch.device(dev)
    if dev.type != "cuda":
        return t.to(dev)
    return pinned_copy(t).to(dev, non_blocking=True)


_NP: dict[str, type[np.generic]] = {
    "float32": np.float32,
    "float64": np.float64,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "bool": np.bool_,
    "int16": np.int16,
    "float16": np.float16,
}


def to_device_many(
    items: Sequence[tuple[npt.ArrayLike, torch.dtype]], dev: str | torch.device
) -> list[torch.Tensor]:
    """Convert `[(array, torch dtype)]` to tensors on `dev` from ONE pinned upload.

    Each array is cast and placed at an 8-byte aligned offset of a byte buffer, uploaded
    non-blocking, and viewed back typed (the augment stage made ~20 small uploads per batch,
    ~0.9 ms of host time).

    Args:
        items: `(array, torch dtype)` pairs.
        dev: Target device.

    Returns:
        One tensor per item, with the array's shape and the requested dtype.
    """
    import torch

    dev = torch.device(dev)
    arrs: list[NDArray] = [
        np.ascontiguousarray(np.asarray(a), _NP[str(t).replace("torch.", "")]) for a, t in items
    ]
    offs: list[int] = []
    n = 0
    for a in arrs:
        offs.append(n)
        n += -(-a.nbytes // 8) * 8
    host = np.zeros(max(n, 8), np.uint8)
    for a, o in zip(arrs, offs):
        host[o : o + a.nbytes] = a.reshape(-1).view(np.uint8)
    buf = torch.from_numpy(host)
    buf = buf.to(dev) if dev.type != "cuda" else pinned_copy(buf).to(dev, non_blocking=True)
    return [
        buf[o : o + a.nbytes].view(t).reshape(a.shape) for a, o, (_, t) in zip(arrs, offs, items)
    ]


@dataclass(frozen=True)
class RandomScale:
    """Scale each sample by a random factor, before a [`RandomCrop`][forebay.RandomCrop].

    ```python
    # RAFT's FlowAugmentor: 0.87 to 1.52 times, and up to 1.15 times more on one axis.
    pipe.transform(
        forebay.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        forebay.HFlip(),
        forebay.RandomCrop((368, 768)),
    )
    ```

    Factors are drawn evenly on a logarithmic scale, so halving is as likely as doubling. Scaling
    and cropping are one resample. The samples of a batch differ in size after it, so a
    `RandomCrop` must follow. A factor too small for the crop to fit is raised until it does.

    Every target column is transformed by its role, as described in the `forebay.geometric` module.
    A vector field's values are scaled by the drawn factors, not by the ratio of the rounded sizes.

    Args:
        scale: The smallest and largest factor, such as `(0.5, 2.0)`.
        stretch: The largest factor by which each axis is also stretched on its own, at least 1. The
            factor is drawn from `1 / stretch` to `stretch`.
        stretch_p: The probability of stretching the axes separately.
        p: The probability of scaling at all. Otherwise the sample keeps its size.
        margin: The pixels by which a scaled sample must exceed the crop on each axis.

    Raises:
        ValueError: `p` or `stretch_p` is not from 0 to 1, `scale` is not positive or is reversed,
            `stretch` is below 1, or `margin` is negative.
    """

    scale: tuple[float, float]
    _: KW_ONLY
    stretch: float = 1.0
    stretch_p: float = 1.0
    p: float = 1.0
    margin: int = 0

    def __post_init__(self) -> None:
        fields(fraction, self, "p stretch_p")
        fields(positive_span, self, "scale")
        fields(zero_or_more, self, "margin")
        if not self.stretch >= 1:
            raise ValueError(f"RandomScale(stretch=): a factor of at least 1, not {self.stretch}")


@dataclass(frozen=True)
class RandomCrop:
    """Crop `size` at a random position of each sample.

    It works on the decoded batch, whose images have one size, and moves every target column by its
    role. For a random crop of stored images inside the decoder, use
    [`RandomResizedCrop`][forebay.RandomResizedCrop]. Flips of the same chain apply before the crop.

    Args:
        size: The output size: an int for a square, or `(height, width)`.

    Raises:
        TypeError: `size` is not a whole number or a pair of them.
        ValueError: `size` is below 1.
    """

    size: int | tuple[int, int]

    def __post_init__(self) -> None:
        from forebay.sizing import _check_size

        _check_size(self.size, "forebay.RandomCrop(size=)")


@dataclass(frozen=True)
class _ScaleCrop:
    """A chain's `RandomScale` and `RandomCrop` as the engine's one op.

    `scale` and `stretch` are exponents of 2."""

    size: tuple[int, int]
    scale: tuple[float, float] = (0.0, 0.0)
    stretch: float = 0.0
    stretch_p: float = 0.0
    p: float = 0.0
    margin: int = 0


def _exponent(factor: float) -> float:
    """The exponent of 2 that gives `factor`, to 12 decimals (`2**0.6` gives 0.6 exactly)."""
    return round(math.log2(factor), 12)


def lowered(ops: Sequence[Any]) -> list[Any]:
    """`ops` with their `RandomScale` and `RandomCrop` as one `_ScaleCrop`.

    Raises:
        ValueError: A `RandomScale` has no `RandomCrop` after it, or either is repeated."""
    scales = [i for i, o in enumerate(ops) if isinstance(o, RandomScale)]
    crops = [i for i, o in enumerate(ops) if isinstance(o, RandomCrop)]
    if not scales and not crops:
        return list(ops)
    if len(scales) > 1 or len(crops) > 1:
        raise ValueError("transform: at most one RandomScale and one RandomCrop")
    if not crops or (scales and scales[0] > crops[0]):
        raise ValueError(
            "transform: RandomScale gives every sample its own size, so a crop to one size follows "
            "it: add forebay.RandomCrop((height, width)) after it"
        )
    size = ops[crops[0]].size
    one = _ScaleCrop((size, size) if isinstance(size, int) else (int(size[0]), int(size[1])))
    if scales:
        o: RandomScale = ops[scales[0]]
        one = _ScaleCrop(
            one.size,
            scale=(_exponent(o.scale[0]), _exponent(o.scale[1])),
            stretch=_exponent(o.stretch),
            stretch_p=o.stretch_p,
            p=o.p,
            margin=o.margin,
        )
    return [
        one if i == crops[0] else o for i, o in enumerate(ops) if not isinstance(o, RandomScale)
    ]


@dataclass(frozen=True)
class HFlip:
    """Mirror every target horizontally: images, masks, flow, points, boxes and intrinsics.

    A vector field's x component is negated. With [`RandomScale`][forebay.RandomScale] and
    [`RandomCrop`][forebay.RandomCrop], the flip applies after the resize and before the crop.

    Args:
        p: The probability of flipping a sample.
        pairs: `(i, j)` index pairs of points that swap places when the sample is flipped, so that
            left and right landmarks keep their meaning, as in 300W's 68-point mirror map or COCO's
            left and right joints. When empty, points are mirrored but keep their indices.

    Raises:
        ValueError: `p` is not from 0 to 1.
    """

    p: float = 0.5
    _: KW_ONLY
    pairs: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        fields(fraction, self, "p")


@dataclass(frozen=True)
class VFlip:
    """Mirror every target vertically: images, masks, flow, points, boxes and intrinsics.

    A vector field's y component is negated.

    Args:
        p: The probability of flipping a sample.

    Raises:
        ValueError: `p` is not from 0 to 1.
    """

    p: float = 0.1

    def __post_init__(self) -> None:
        fields(fraction, self, "p")


@dataclass(frozen=True)
class RandomAffine:
    """Apply a random affine transform about the output's centre, as torchvision's `RandomAffine`.

    The transform acts on the engine's output, after any crop, and moves every target by its role; a
    vector field is transformed by the affine's linear part. Pixels that come from outside the image
    before the transform take `fill`. The parameters are drawn from one of two distributions, chosen
    by `dist`:

    | parameter | `forebay.Dist.UNIFORM` | `forebay.Dist.NORMAL` |
    |---|---|---|
    | angle, counter-clockwise | `U(-degrees, degrees)`; `U(lo, hi)` for a pair | `N(0, degrees)` |
    | translation per axis | `round(U(-t, t) x size)` pixels | `N(0, t) x size` pixels, unrounded |
    | scale | `U(lo, hi)` | `N(1, scale)` |
    | shear | `U(-s, s)` degrees along x, or x and y ranges for a 4-tuple | none |

    The normal distribution suits face and pose alignment recipes, such as STAR's.

    Args:
        degrees: The rotation in degrees: a number `d` for `U(-d, d)` or a pair `(lo, hi)`. With
            `Dist.NORMAL`, a number: the standard deviation.
        translate: `(tx, ty)`: the largest translation as a fraction of the output's width and
            height. With `Dist.NORMAL`, the standard deviations. `None` means no translation.
        scale: `(lo, hi)`: the scale range. With `Dist.NORMAL`, a number: the standard deviation
            around 1. `None` keeps the scale at 1.
        shear: The shear in degrees: a number `s` for an x-shear in `U(-s, s)`, a pair for the x
            range, or a 4-tuple for the x and y ranges. `None` means no shear. Ignored with
            `Dist.NORMAL`.
        p: The probability of transforming a sample.
        fill: The fill per channel, from 0 to 255, for pixels from outside the image. timm's
            RandAugment uses the ImageNet mean, `(124, 116, 104)`.
        dist: The [`forebay.Dist`][forebay.Dist] that the parameters are drawn from.

    Raises:
        TypeError: `dist` is a string, or `scale` is a number without `Dist.NORMAL`.
        ValueError: `p` is not from 0 to 1, a translation is negative, `scale` is not positive, or a
            range is reversed.
    """

    degrees: float | tuple[float, float] = 0.0
    _: KW_ONLY
    translate: tuple[float, float] | None = None
    scale: float | tuple[float, float] | None = None
    shear: float | tuple[float, float] | tuple[float, float, float, float] | None = None
    p: float = 1.0
    fill: tuple[float, ...] = (0, 0, 0)
    dist: Dist = Dist.UNIFORM

    def __post_init__(self) -> None:
        fields(fraction, self, "p")
        object.__setattr__(self, "dist", Dist.of(self.dist, "RandomAffine(dist=)"))
        if self.translate is not None:
            for t in self.translate:
                not_negative(t, "RandomAffine(translate=)")
        if self.dist is Dist.UNIFORM and isinstance(self.scale, (tuple, list)):
            positive_span(self.scale, "RandomAffine(scale=)")
        if isinstance(self.degrees, (tuple, list)):
            span(self.degrees, "RandomAffine(degrees=)")


GeometricOp: TypeAlias = "RandomScale | RandomCrop | HFlip | VFlip | RandomAffine | RandAugment"


def _range(v: float | Sequence[float] | None, name: str) -> tuple[float, float]:
    if v is None:
        return (0.0, 0.0)
    if isinstance(v, (int, float)):
        if v < 0:
            raise ValueError(f"{name}: a non-negative number or a range")
        return (-float(v), float(v))
    lo, hi = (float(x) for x in v)
    return (lo, hi)


def _sigma(v: float | tuple[float, ...] | None, name: str) -> float:
    """A number (dist=NORMAL's sigma; None: 0)."""
    if v is None:
        return 0.0
    if not isinstance(v, (int, float)):
        raise TypeError(f"RandomAffine(dist=NORMAL): {name} is a number (the sigma), got {v!r}")
    return float(v)


def _shear(sh: float | tuple[float, ...] | None) -> tuple[tuple[float, float], tuple[float, float]]:
    """RandomAffine.shear as (x range, y range)."""
    if sh is None:
        return (0.0, 0.0), (0.0, 0.0)
    if isinstance(sh, (int, float)):
        return _range(sh, "shear"), (0.0, 0.0)
    if len(sh) == 2:
        return (float(sh[0]), float(sh[1])), (0.0, 0.0)
    return (float(sh[0]), float(sh[1])), (float(sh[2]), float(sh[3]))


def _affine_inverse(angle: F64, tx: F64, ty: F64, scale: F64, shx: F64, shy: F64) -> F64:
    """Return torchvision's `_get_inverse_affine_matrix` (centre 0) per sample.

    `[n, 3, 3]` matrices mapping output coordinates relative to the centre to input coordinates
    relative to the centre.
    """
    rot = np.radians(angle)
    sx, sy = np.radians(shx), np.radians(shy)
    a = np.cos(rot - sy) / np.cos(sy)
    b = -np.cos(rot - sy) * np.tan(sx) / np.cos(sy) - np.sin(rot)
    c = np.sin(rot - sy) / np.cos(sy)
    d = -np.sin(rot - sy) * np.tan(sx) / np.cos(sy) + np.cos(rot)
    m = np.zeros((len(angle), 3, 3))
    m[:, 0, 0], m[:, 0, 1] = d / scale, -b / scale
    m[:, 1, 0], m[:, 1, 1] = -c / scale, a / scale
    m[:, 0, 2] = m[:, 0, 0] * -tx + m[:, 0, 1] * -ty
    m[:, 1, 2] = m[:, 1, 0] * -tx + m[:, 1, 1] * -ty
    m[:, 2, 2] = 1.0
    return m


def _native_geo(ops: Sequence[GeometricOp]) -> list[_forebay.GeoOp]:
    """The geometric ops as forebay_plan::augment's spec ([forebay._forebay.GeoOp], from Rust)."""
    from forebay._forebay import GeoOp

    spec: list[GeoOp] = []
    for o in lowered(ops):
        if isinstance(o, _ScaleCrop):
            spec.append(
                GeoOp.ScaleCrop(
                    size=(int(o.size[0]), int(o.size[1])),
                    scale=(float(o.scale[0]), float(o.scale[1])),
                    stretch=float(o.stretch),
                    stretch_p=float(o.stretch_p),
                    p=float(o.p),
                    margin=float(o.margin),
                )
            )
        elif isinstance(o, HFlip):
            spec.append(GeoOp.HFlip(p=float(o.p), pairs=[(int(i), int(j)) for i, j in o.pairs]))
        elif isinstance(o, VFlip):
            spec.append(GeoOp.VFlip(p=float(o.p)))
        elif isinstance(o, RandomAffine):
            tr = o.translate or (0.0, 0.0)
            if o.dist is Dist.NORMAL:
                dg, sc = (_sigma(o.degrees, "degrees"), 0.0), (_sigma(o.scale, "scale"), 0.0)
                shx, shy = (0.0, 0.0), (0.0, 0.0)
            else:
                dg = _range(o.degrees, "degrees")
                sc_ = o.scale or (1.0, 1.0)
                if isinstance(sc_, (int, float)):
                    raise TypeError(
                        f"RandomAffine: scale is a (lo, hi) range unless dist=NORMAL, got {sc_!r}"
                    )
                sc = sc_
                shx, shy = _shear(o.shear)
            f2: Callable[[Sequence[float]], tuple[float, float]] = lambda v: (
                float(v[0]),
                float(v[1]),
            )  # noqa: E731
            spec.append(
                GeoOp.Affine(
                    normal=o.dist is Dist.NORMAL,
                    degrees=f2(dg),
                    translate=f2(tr),
                    scale=f2(sc),
                    shear_x=f2(shx),
                    shear_y=f2(shy),
                    fill=[float(v) for v in o.fill],
                    p=float(o.p),
                )
            )
        elif isinstance(o, RandAugment):
            spec.append(GeoOp.RandAugment(spec=_native_ra(o)))
        else:
            raise TypeError(f"unknown geometric op {o!r}")
    return spec


def _from_native(d: Mapping[str, _DrawValue]) -> Params:
    """forebay_plan::augment's (bytes, dtype, shape) arrays as numpy arrays (other values as is)."""
    return {
        k: (
            np.frombuffer(v[0], v[1]).reshape(v[2]).copy()
            if isinstance(v, tuple) and isinstance(v[0], bytes)
            else v
        )
        for k, v in d.items()
    }


def params(
    ops: Sequence[GeometricOp], draw_keys: Sequence[int] | NDArray, H: int, W: int
) -> Params:
    """Make the geometric draws in Rust (`forebay_plan::augment`).

    One call per batch with the GIL released; `params_reference` is the same draws in Python.

    Args:
        ops: Geometric ops, in order.
        draw_keys: Each sample's draw key (`batch["draw"]`).
        H: Input height in pixels.
        W: Input width in pixels.

    Returns:
        The draws and maps, as in `params_reference` (`ch`, `cw` as ints).
    """
    from forebay import _forebay

    pos = np.asarray(draw_keys, np.int64).reshape(-1)
    d = _from_native(_forebay.augment_draws(_native_geo(ops), None, pos, int(H), int(W)))
    d["ch"], d["cw"] = int(d["ch"]), int(d["cw"])
    return d


def params_reference(
    ops: Sequence[GeometricOp], draw_keys: Sequence[int] | NDArray, H: int, W: int
) -> Params:
    """Make the geometric draws in Python, as a reference for `params` to be tested against.

    For each sample, the result holds the resize factors `sx` and `sy`, the flips `fx` and `fy`
    (each +1 or -1), the scaled size `sh` and `sw`, the crop's origin `y0` and `x0`, and the output
    size `(ch, cw)`. It also holds the maps between images, in continuous pixel coordinates, where
    pixel `i` spans `[i, i + 1)`:

    - `crop`, `[n, 3, 3]`, from the output before the affine to the source;
    - `affine_inv`, `[n, 3, 3]`, from the output to the output before the affine, or the identity
      without `RandomAffine`;
    - `inv = crop @ affine_inv`, from the output to the source, and `fwd`, from the source to the
      output;
    - `between`, `[n, k, 3, 3]`, from the output to the images between `RandAugment`'s layers;
    - `fill`, the `(r, g, b)` fill, and `affine`, whether pixels from outside the image take it.

    Args:
        ops: The geometric ops, in the order they apply.
        draw_keys: Each sample's draw key (`batch["draw"]`).
        H: The input height, in pixels.
        W: The input width, in pixels.

    Returns:
        The draws and maps above, by name.

    Raises:
        ValueError: The crop is larger than the scaled input, or `RandAugment` comes with other ops.
    """
    n = len(draw_keys)
    u: Callable[[_D, int], F64] = lambda op, k: uniform(draw_keys, int(op), k)  # noqa: E731
    sx = np.ones(n)
    sy = np.ones(n)
    fx = np.ones(n)
    fy = np.ones(n)
    ch, cw = H, W
    aff: RandomAffine | None = None
    ra: RandAugment | None = None
    for o in lowered(ops):
        if isinstance(o, _ScaleCrop):
            ch, cw = o.size
            min_s = max((ch + o.margin) / H, (cw + o.margin) / W)
            s = 2 ** (o.scale[0] + (o.scale[1] - o.scale[0]) * u(_D.ScaleCrop, 0))
            st = u(_D.ScaleCrop, 1) < o.stretch_p
            ax = np.where(st, s * 2 ** (-o.stretch + 2 * o.stretch * u(_D.ScaleCrop, 2)), s)
            ay = np.where(st, s * 2 ** (-o.stretch + 2 * o.stretch * u(_D.ScaleCrop, 3)), s)
            ax, ay = np.maximum(ax, min_s), np.maximum(ay, min_s)
            on = u(_D.ScaleCrop, 4) < o.p
            sx, sy = np.where(on, ax, 1.0), np.where(on, ay, 1.0)
        elif isinstance(o, HFlip):
            fx = np.where(u(_D.HFlip, 0) < o.p, -1.0, 1.0)
        elif isinstance(o, VFlip):
            fy = np.where(u(_D.VFlip, 0) < o.p, -1.0, 1.0)
        elif isinstance(o, RandomAffine):
            aff = o
        elif isinstance(o, RandAugment):
            if len(ops) > 1:
                raise ValueError("RandAugment runs with no other geometric op")
            ra = o
        else:
            raise TypeError(f"unknown geometric op {o!r}")
    sh, sw = np.round(H * sy), np.round(W * sx)
    if (sh < ch).any() or (sw < cw).any():
        raise ValueError(f"crop {(ch, cw)} larger than the (scaled) input {(H, W)}")
    # RAFT: randint(0, scaled - crop).
    y0 = np.floor(u(_D.Crop, 0) * (sh - ch)).astype(np.int64)
    x0 = np.floor(u(_D.Crop, 1) * (sw - cw)).astype(np.int64)
    # Crop map: source x = (W / sw) * (x0 + o) (flipped: sw - x0 - o), per axis.
    crop = np.zeros((n, 3, 3))
    kx, ky = W / sw, H / sh
    crop[:, 0, 0] = fx * kx
    crop[:, 0, 2] = kx * np.where(fx < 0, sw - x0, x0)
    crop[:, 1, 1] = fy * ky
    crop[:, 1, 2] = ky * np.where(fy < 0, sh - y0, y0)
    crop[:, 2, 2] = 1.0
    ainv = np.tile(np.eye(3), (n, 1, 1))
    fill: tuple[float, ...] = (0.0, 0.0, 0.0)
    if aff is not None:
        on = u(_D.Affine, 0) < aff.p
        tr = aff.translate or (0.0, 0.0)
        if aff.dist is Dist.NORMAL:

            def z(k: int) -> F64:
                return normal(draw_keys, int(_D.Affine), k)

            angle = _sigma(aff.degrees, "degrees") * z(10)
            tx, ty = tr[0] * cw * z(12), tr[1] * ch * z(14)
            scale = 1.0 + _sigma(aff.scale, "scale") * z(16)
            sh_ = None
        else:
            dg, sc, sh_ = _range(aff.degrees, "degrees"), aff.scale or (1.0, 1.0), aff.shear
            if isinstance(sc, (int, float)):
                raise TypeError(
                    f"RandomAffine: scale is a (lo, hi) range unless dist=NORMAL, got {sc!r}"
                )
            angle = dg[0] + (dg[1] - dg[0]) * u(_D.Affine, 1)
            tx = np.round((2 * u(_D.Affine, 2) - 1) * tr[0] * cw)
            ty = np.round((2 * u(_D.Affine, 3) - 1) * tr[1] * ch)
            scale = sc[0] + (sc[1] - sc[0]) * u(_D.Affine, 4)
        shx_r, shy_r = _shear(sh_)
        shx = shx_r[0] + (shx_r[1] - shx_r[0]) * u(_D.Affine, 5)
        shy = shy_r[0] + (shy_r[1] - shy_r[0]) * u(_D.Affine, 6)
        m = _affine_inverse(
            np.where(on, angle, 0.0),
            np.where(on, tx, 0.0),
            np.where(on, ty, 0.0),
            np.where(on, scale, 1.0),
            np.where(on, shx, 0.0),
            np.where(on, shy, 0.0),
        )
        # About the output centre: q = C m C^-1 o.
        c = np.array([[1.0, 0, cw / 2], [0, 1.0, ch / 2], [0, 0, 1.0]])
        ci = np.array([[1.0, 0, -cw / 2], [0, 1.0, -ch / 2], [0, 0, 1.0]])
        ainv = c @ m @ ci
        fill = tuple(float(v) for v in aff.fill)
    between = np.zeros((n, 0, 3, 3))
    if ra is not None:
        ainv, between = maps_reference(ra, draw_keys, H, W)
        fill = tuple(float(v) for v in ra.fill)
    inv = crop @ ainv
    return dict(
        sx=sx,
        sy=sy,
        fx=fx,
        fy=fy,
        sh=sh,
        sw=sw,
        y0=y0,
        x0=x0,
        ch=ch,
        cw=cw,
        crop=crop,
        affine_inv=ainv,
        inv=inv,
        fwd=np.linalg.inv(inv),
        fill=fill,
        affine=aff is not None or ra is not None,
        between=between,
    )


@overload
def _grid(
    pr: Params, dev: torch.device, H: int, W: int, with_mask: Literal[False] = False
) -> torch.Tensor: ...
@overload
def _grid(
    pr: Params, dev: torch.device, H: int, W: int, with_mask: Literal[True]
) -> tuple[torch.Tensor, torch.Tensor]: ...
def _grid(
    pr: Params, dev: torch.device, H: int, W: int, with_mask: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Return the grid_sample grid [B, ch, cw, 2] (align_corners False) of the maps in `pr`.

    With `with_mask` also [B, ch, cw] bool: the output pixel comes from inside the pre-affine image.
    """
    import torch

    T: Callable[[npt.ArrayLike], torch.Tensor] = lambda z: to_device(np.asarray(z, np.float64), dev)  # noqa: E731
    ch, cw = pr["ch"], pr["cw"]
    oy, ox = torch.meshgrid(
        torch.arange(ch, device=dev, dtype=torch.float64) + 0.5,
        torch.arange(cw, device=dev, dtype=torch.float64) + 0.5,
        indexing="ij",
    )
    sx, sy = _source(pr, dev)
    grid = torch.stack([sx / W * 2 - 1, sy / H * 2 - 1], -1).float()
    if not with_mask:
        return grid
    inside = torch.ones_like(sx, dtype=torch.bool)
    for m in (pr["affine_inv"], *np.moveaxis(pr["between"], 1, 0)):
        a = T(m)
        qx = a[:, 0, 0, None, None] * ox + a[:, 0, 1, None, None] * oy + a[:, 0, 2, None, None]
        qy = a[:, 1, 0, None, None] * ox + a[:, 1, 1, None, None] * oy + a[:, 1, 2, None, None]
        inside &= (qx >= 0) & (qx < cw) & (qy >= 0) & (qy < ch)
    return grid, inside


def _source(pr: Params, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each output pixel centre's source point (x, y), float64 [B, ch, cw], in pixels."""
    import torch

    ch, cw = pr["ch"], pr["cw"]
    oy, ox = torch.meshgrid(
        torch.arange(ch, device=dev, dtype=torch.float64) + 0.5,
        torch.arange(cw, device=dev, dtype=torch.float64) + 0.5,
        indexing="ij",
    )
    inv = to_device(np.asarray(pr["inv"], np.float64), dev)
    sx = inv[:, 0, 0, None, None] * ox + inv[:, 0, 1, None, None] * oy + inv[:, 0, 2, None, None]
    sy = inv[:, 1, 0, None, None] * ox + inv[:, 1, 1, None, None] * oy + inv[:, 1, 2, None, None]
    return sx, sy


def _nearest(t: torch.Tensor, pr: Params) -> torch.Tensor:
    """Resample [B, C, H, W] by nearest neighbour: the pixel under each source point (0 outside)."""
    import torch

    B, C, H, W = t.shape
    sx, sy = _source(pr, t.device)
    nx, ny = sx.floor().long(), sy.floor().long()
    ok = (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H)
    idx = (ny.clamp(0, H - 1) * W + nx.clamp(0, W - 1)).reshape(B, 1, -1).expand(B, C, -1)
    y = torch.gather(t.float().reshape(B, C, H * W), 2, idx).reshape(B, C, *sx.shape[1:])
    return y * ok[:, None]


def _nchw(
    x: torch.Tensor, role: Role
) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    """(tensor as [B, C, H, W], restore function)."""
    if x.ndim == 3:
        return x[:, None], lambda y: y[:, 0]
    if role is Role.VECTOR_FIELD:
        if x.shape[-1] in (2, 3):
            return x.permute(0, 3, 1, 2), lambda y: y.permute(0, 2, 3, 1).contiguous()
        return x, lambda y: y
    if x.shape[1] in (1, 3, 4) and x.shape[-1] not in (1, 3, 4):
        return x, lambda y: y
    if x.shape[-1] in (1, 3, 4):
        return x.permute(0, 3, 1, 2), lambda y: y.permute(0, 2, 3, 1).contiguous()
    return x, lambda y: y


def _spatial(x: Array, role: Role) -> tuple[int, int]:
    """The (H, W) of a dense target (any array: read from its shape, as `_nchw` lays it out)."""
    s = tuple(int(d) for d in x.shape)
    if len(s) == 5:
        return s[3], s[4]
    if len(s) == 3:
        return s[1], s[2]
    if role is Role.VECTOR_FIELD:
        return (s[1], s[2]) if s[-1] in (2, 3) else (s[2], s[3])
    if s[1] in (1, 3, 4) and s[-1] not in (1, 3, 4):
        return s[2], s[3]
    if s[-1] in (1, 3, 4):
        return s[1], s[2]
    return s[2], s[3]


_DENSE = (Role.IMAGE, Role.MASK, Role.DEPTH, Role.VECTOR_FIELD)


def _targets_of(targets: Mapping[str, Role | str]) -> dict[str, Role]:
    """{column: forebay.Role} (strings raise, naming the member)."""
    return {c: Role.of(r, f"geometric targets[{c!r}]") for c, r in targets.items()}


def _input_size(
    batch: Batch, targets: Mapping[str, Role], size: tuple[int, int] | None
) -> tuple[int, int]:
    """The input (H, W) every dense target shares (or `size`)."""
    spatial = [c for c, r in targets.items() if r in _DENSE and c in batch]
    if not spatial and size is None:
        raise ValueError(
            f"geometric: no image / mask / depth / vector_field target among {sorted(targets)}"
        )
    H, W = size if size is not None else _spatial(batch[spatial[0]], targets[spatial[0]])
    for c in spatial[1:]:
        if _spatial(batch[c], targets[c]) != (H, W):
            raise ValueError(
                f"geometric: {c} is {_spatial(batch[c], targets[c])}, {spatial[0]} is {(H, W)}"
            )
    return H, W


_EXECS: dict[tuple[tuple[GeometricOp, ...], int], _forebay.GeometricExec] = {}


def _exec(ops: Sequence[GeometricOp], device: int) -> _forebay.GeometricExec | None:
    """The Rust executor of `ops` (cached per ops and device), or None without CUDA."""
    from forebay import _forebay

    if not hasattr(_forebay, "GeometricExec"):
        return None
    key = (tuple(ops), int(device))

    def make() -> _forebay.GeometricExec:
        from forebay.kernels import ensure_compiled

        ensure_compiled(device)
        return _forebay.GeometricExec(_native_geo(ops), device=int(device))

    return once(_EXECS, key, make)


_CPU_EXECS: dict[tuple[GeometricOp, ...], _forebay.CpuGeometricExec] = {}


def _cpu_exec(ops: Sequence[GeometricOp]) -> _forebay.CpuGeometricExec | None:
    """The CPU executor of `ops` (forebay_augment; cached per ops), or None if there is none."""
    from forebay import _forebay

    if not hasattr(_forebay, "CpuGeometricExec"):
        return None
    return once(_CPU_EXECS, tuple(ops), lambda: _forebay.CpuGeometricExec(_native_geo(ops)))


def _role(role: Role) -> _forebay.Role:
    """An forebay.Role as the Rust Role (VECTOR_FIELD -> Role.VectorField)."""
    from forebay import _forebay

    native: _forebay.Role = getattr(
        _forebay.Role, "".join(w.capitalize() for w in role.value.split("_"))
    )
    return native


def apply(
    batch: Batch,
    ops: Sequence[GeometricOp],
    targets: Mapping[str, Role | str],
    draw_keys: Sequence[int] | NDArray | None = None,
    size: tuple[int, int] | None = None,
) -> Batch:
    """Apply geometric ops to a batch, moving every target column by its role, one draw per sample.

    The draws are the same ones the augment stage makes for the same ops and draw_keys. On CUDA, the
    work runs in Rust through `forebay._forebay.GeometricExec`, which makes the draws, uploads them
    once and launches one kernel per target. For host arrays, such as NumPy or CPU PyTorch,
    `forebay._forebay.CpuGeometricExec` makes the same draws and does the kernels' arithmetic on the
    CPU. [`apply_reference`][forebay.geometric.apply_reference] is a PyTorch implementation that the
    tests compare against.

    Args:
        batch: Column names mapped to arrays or tensors. It needs `batch["draw"]` (or
            `batch["position"]`) unless `draw_keys` is given.
        ops: The geometric ops, in the order they apply.
        targets: Each column's [`forebay.Role`][forebay.Role]. Columns not listed are copied
            unchanged.
        draw_keys: Each sample's draw key. `None` reads `batch["draw"]`.
        size: The input `(H, W)`, needed when no image-like target gives it, as with only points or
            boxes.

    Returns:
        A new batch with the transformed columns.

    Raises:
        ValueError: There is no dense target and no `size`, or the dense targets have different
            sizes.
    """
    from forebay._arrays import cuda_device, host_input, is_host, wrap_like
    from forebay.host import stage_pool

    pos = np.asarray(batch_draws(batch) if draw_keys is None else draw_keys, np.int64)
    targets = _targets_of(targets)
    _input_size(batch, targets, size)
    live = [c for c, r in targets.items() if c in batch and r is not Role.NONE]
    dev = cuda_device(batch[live[0]]) if live else None
    ex = _exec(ops, dev) if dev is not None else None
    if ex is None and live and all(is_host(batch[c]) for c in live):
        cx = _cpu_exec(ops)
        if cx is not None:
            houts = cx.run(
                [(_role(targets[c]), host_input(batch[c])) for c in live],
                pos,
                None if size is None else (int(size[0]), int(size[1])),
                pool=stage_pool(),
            )
            out = dict(batch)
            out.update({c: wrap_like(t, batch[c]) for c, t in zip(live, houts)})
            return out
    if ex is None:
        return apply_reference(batch, ops, targets, pos, size)
    outs = ex.run(
        [(_role(targets[c]), batch[c]) for c in live],
        pos,
        None if size is None else (int(size[0]), int(size[1])),
    )
    out = dict(batch)
    out.update({c: wrap_like(t, batch[c]) for c, t in zip(live, outs)})
    return out


def apply_reference(
    batch: Batch,
    ops: Sequence[GeometricOp],
    targets: Mapping[str, Role | str],
    draw_keys: Sequence[int] | NDArray | None = None,
    size: tuple[int, int] | None = None,
) -> Batch:
    """Apply geometric ops with PyTorch on the CPU: the reference the native path is tested against.

    Dense targets are resampled with `grid_sample`, and points, boxes and intrinsics are mapped with
    the forward matrices. A video target, `[B, T, ...]`, gets one draw per clip, and every frame
    goes through the same grid.

    Args:
        batch: Column names mapped to arrays or tensors. It needs `batch["draw"]` (or
            `batch["position"]`) unless `draw_keys` is given.
        ops: The geometric ops, in the order they apply.
        targets: Each column's [`forebay.Role`][forebay.Role].
        draw_keys: Each sample's draw key. `None` reads `batch["draw"]`.
        size: The input `(H, W)`, needed when no image-like target gives it, as with only points or
            boxes.

    Returns:
        A new batch with the transformed columns.

    Raises:
        ValueError: There is no dense target and no `size`, the dense targets have different sizes,
            or a role is not supported.
    """
    # Check the arguments first, so a bad role is reported without torch.
    targets = _targets_of(targets)
    import torch
    import torch.nn.functional as F

    pos = np.asarray(batch_draws(batch) if draw_keys is None else draw_keys, np.int64)
    H, W = _input_size(batch, targets, size)
    spatial = [c for c, r in targets.items() if r in _DENSE and c in batch]
    pr = params(ops, pos, H, W)
    dev = (
        batch[spatial[0]].device
        if spatial
        else next(batch[c] for c in targets if c in batch).device
    )
    grid, inside = _grid(pr, dev, H, W, with_mask=True) if spatial else (None, None)
    out = dict(batch)
    for c, role in targets.items():
        if c not in batch or role is Role.NONE:
            continue
        x = batch[c]
        if role in _DENSE and x.ndim == 5:
            # Video clips: one draw per clip, every frame through the same grid.
            B, T = x.shape[:2]
            g = apply_reference(
                {"draw": pos, c: x.reshape(B * T, *x.shape[2:])}, ops, {c: role}, np.repeat(pos, T)
            )
            out[c] = g[c].reshape(B, T, *g[c].shape[1:])
            continue
        if role in _DENSE:
            # A dense target is in `spatial`.
            assert grid is not None and inside is not None
            t, back = _nchw(x, role)
            if role is Role.MASK:
                y = _nearest(t, pr)
            else:
                y = F.grid_sample(t.float(), grid, mode="bilinear", align_corners=False)
            if role is Role.VECTOR_FIELD:
                # Vectors through the forward linear map: the drawn scale and flips (RAFT scales
                # flow by the draw, not the rounded size), then the affine's rotation/shear/scale.
                sf = np.zeros((len(pos), 2, 2))
                sf[:, 0, 0], sf[:, 1, 1] = pr["sx"] * pr["fx"], pr["sy"] * pr["fy"]
                L = to_device(np.linalg.inv(pr["affine_inv"])[:, :2, :2] @ sf, dev, torch.float32)
                u0, u1 = y[:, 0].clone(), y[:, 1]
                y[:, 0] = L[:, 0, 0, None, None] * u0 + L[:, 0, 1, None, None] * u1
                y[:, 1] = L[:, 1, 0, None, None] * u0 + L[:, 1, 1, None, None] * u1
            if pr["affine"]:
                fill = torch.zeros(y.shape[1], device=dev)
                if role is Role.IMAGE and y.shape[1] == 3:
                    fill = to_device(np.asarray(pr["fill"], np.float32), dev)
                    if t.dtype != torch.uint8:
                        fill = fill / 255
                y = torch.where(inside[:, None], y, fill[None, :, None, None])
            if t.dtype == torch.uint8:
                y = y.round_().clamp_(0, 255).to(torch.uint8)
            elif t.dtype != torch.float32:
                y = y.to(t.dtype)
            out[c] = back(y)
        elif role in (Role.POINTS, Role.POINTS_INDEX, Role.BOXES):
            # fwd maps output <- source.
            f = to_device(pr["fwd"], x.device, torch.float32)

            def m(px: torch.Tensor, py: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                ex = (None,) * (px.ndim - 1)
                k: Callable[[int, int], torch.Tensor] = lambda i, j: f[(slice(None), i, j) + ex]  # noqa: E731
                return k(0, 0) * px + k(0, 1) * py + k(0, 2), k(1, 0) * px + k(1, 1) * py + k(1, 2)

            p = x.float().clone()
            if role in (Role.POINTS, Role.POINTS_INDEX):
                # Pixel-index coordinates: centres at integers.
                h = 0.5 if role is Role.POINTS_INDEX else 0.0
                p[..., 0], p[..., 1] = m(p[..., 0] + h, p[..., 1] + h)
                p[..., 0] -= h
                p[..., 1] -= h
                pairs = [q for o in ops if isinstance(o, HFlip) for q in o.pairs]
                # Host draws: no device sync.
                if pairs and bool((pr["fx"] < 0).any()):
                    flipped = to_device(pr["fx"] < 0, x.device)
                    pn = np.arange(p.shape[-2])
                    for i, j in pairs:
                        pn[i], pn[j] = j, i
                    perm = to_device(pn, x.device)
                    fl = flipped.view((-1,) + (1,) * (p.ndim - 1))
                    p = torch.where(fl, p[..., perm, :], p)
            else:
                # A box's four corners, then their enclosing box.
                xs = [
                    m(p[..., 0], p[..., 1]),
                    m(p[..., 2], p[..., 1]),
                    m(p[..., 0], p[..., 3]),
                    m(p[..., 2], p[..., 3]),
                ]
                X = torch.stack([q[0] for q in xs], -1)
                Y = torch.stack([q[1] for q in xs], -1)
                p[..., 0], p[..., 2] = X.min(-1).values, X.max(-1).values
                p[..., 1], p[..., 3] = Y.min(-1).values, Y.max(-1).values
                # Padding (a box of zeros) stays zeros.
                p[..., :4] = torch.where((x[..., :4] == 0).all(-1, keepdim=True), 0.0, p[..., :4])
            out[c] = p
        elif role is Role.INTRINSICS:
            # Camera matrices [B, 3, 3] (OpenCV: pixel centres at integer coordinates) follow the
            # image: K' = T(-1/2) F T(1/2) K, F the forward map in forebay's continuous coordinates.
            f = to_device(pr["fwd"], x.device, torch.float64)
            t = torch.eye(3, dtype=torch.float64, device=x.device)
            tp, tm = t.clone(), t.clone()
            tp[0, 2] = tp[1, 2] = 0.5
            tm[0, 2] = tm[1, 2] = -0.5
            out[c] = (tm @ f @ tp @ x.to(torch.float64)).to(x.dtype)
        else:
            raise ValueError(f"geometric: role {role!r} of {c}")
    return out


def crop_points(
    points: npt.ArrayLike,
    crop: npt.ArrayLike,
    size: int | Sequence[int],
    coords: Coords = Coords.INDEX,
    flip: npt.ArrayLike | None = None,
) -> F64:
    """Map points from a source image into the coordinates of an engine's output.

    Use it to move landmarks or keypoints given in source pixels into the cropped and resized image
    that a engine delivered, using the crop rectangle and flips the engine reports.

    Args:
        points: Points `(..., n, 2)` as `(x, y)` in source pixels.
        crop: `(..., 4)`: the source rectangle `(x, y, w, h)` that the output covers, in continuous
            coordinates, as engines report it in `batch["crop"]`. A square `(x, y, side)` with three
            values also works.
        size: The output's side, or its `(h, w)`.
        coords: The coordinate convention, used for both input and output. With
            [`forebay.Coords.INDEX`][forebay.Coords], an integer is a pixel centre, as in 300W,
            WFLW, STAR and COCO keypoints. With `CONTINUOUS`, pixel centres are at +0.5, as for
            boxes and polygons.
        flip: `(...)` booleans: whether each item was mirrored, as in `batch["flip"]`. `None` means
            no flips.

    Returns:
        float64 points `(..., n, 2)` in the output, in the same `coords` convention.

    Raises:
        TypeError: `coords` is a string rather than a `forebay.Coords`.
    """
    import numpy as np

    coords = Coords.of(coords, "crop_points(coords=)")
    c = np.asarray(crop, np.float64)
    h = 0.5 if coords is Coords.INDEX else 0.0
    oh, ow = (size, size) if isinstance(size, (int, np.integer)) else size
    cw = c[..., 2]
    ch = c[..., 3] if c.shape[-1] > 3 else c[..., 2]
    p = np.asarray(points, np.float64) + h
    x = (p[..., 0] - c[..., None, 0]) * (ow / cw)[..., None]
    y = (p[..., 1] - c[..., None, 1]) * (oh / ch)[..., None]
    if flip is not None:
        f = np.asarray(flip, bool)[..., None]
        x = np.where(f, ow - x, x)
    return np.stack([x, y], -1) - h


def crop_boxes(
    boxes: npt.ArrayLike,
    crop: npt.ArrayLike,
    size: int | Sequence[int],
    flip: npt.ArrayLike | None = None,
) -> F64:
    """Map `(x0, y0, x1, y1)` boxes from a source image into the coordinates of an engine's output.

    The boxes use continuous coordinates, as described in
    [`crop_points`][forebay.geometric.crop_points]. For a mirrored item, each box's `x0` and `x1`
    are swapped back into order.

    Args:
        boxes: Boxes `(..., n, 4)` as `(x0, y0, x1, y1)` in source pixels.
        crop: `(..., 4)`: the source rectangle `(x, y, w, h)` that the output covers, as in
            `batch["crop"]`.
        size: The output's side, or its `(h, w)`.
        flip: `(...)` booleans: whether each item was mirrored, as in `batch["flip"]`. `None` means
            no flips.

    Returns:
        float64 xyxy boxes `(..., n, 4)` in the output.
    """
    import numpy as np

    b = np.asarray(boxes, np.float64)
    p = crop_points(
        b.reshape(*b.shape[:-1], 2, 2).reshape(*b.shape[:-2], -1, 2),
        crop,
        size,
        Coords.CONTINUOUS,
        flip,
    )
    p = p.reshape(*b.shape[:-1], 2, 2)
    lo, hi = np.minimum(p[..., 0, :], p[..., 1, :]), np.maximum(p[..., 0, :], p[..., 1, :])
    return np.concatenate([lo, hi], -1)


def crop_intrinsics(
    K: npt.ArrayLike | torch.Tensor, crop: npt.ArrayLike | torch.Tensor, size: Sequence[int]
) -> torch.Tensor:
    """Return camera matrices after an engine's crop + resize.

    Flips are not in an engine's crop box (use `.transform` flips, which map intrinsics
    themselves).

    Args:
        K: Camera matrices `[B, 3, 3]` (OpenCV convention).
        crop: `[B, 4]` source box `(x, y, w, h)` (`batch["crop"]`).
        size: Output `(h, w)`.

    Returns:
        float64 tensor `[B, 3, 3]`.
    """
    import torch

    K = torch.as_tensor(K, dtype=torch.float64)
    cr = torch.as_tensor(crop, dtype=torch.float64, device=K.device)
    sx, sy = size[1] / cr[:, 2], size[0] / cr[:, 3]
    A = torch.zeros(len(cr), 3, 3, dtype=torch.float64, device=K.device)
    A[:, 0, 0], A[:, 1, 1], A[:, 2, 2] = sx, sy, 1.0
    # x_cv' = (x_cv + 1/2 - x0) sx - 1/2
    A[:, 0, 2] = (0.5 - cr[:, 0]) * sx - 0.5
    A[:, 1, 2] = (0.5 - cr[:, 1]) * sy - 0.5
    return A @ K


class Geometric:
    """The map stage of a [`Pipeline.transform`][forebay.Pipeline.transform] chain of geometric ops.

    Args:
        ops: Geometric ops, in order.
        targets: `{column: role}`, as the sources and stages declare them; `None`: the images alone.
        images: The transformed image columns (`image` too when the batch has it and nothing else is
            named).
        salt: Mixed into the draw keys: the images' random group's (0: the samples' own draws).
    """

    def __init__(
        self,
        ops: Sequence[GeometricOp],
        targets: Mapping[str, Role | str] | None,
        images: Sequence[str] = (),
        salt: int = 0,
    ) -> None:
        self.ops, self.targets, self.salt = tuple(ops), targets, salt
        self.images = tuple(images)

    def _targets(self, batch: Batch) -> dict[str, Role]:
        if self.targets is not None:
            resolved = _targets_of(self.targets)
            # (the transformed image columns join the explicit targets, as images)
            resolved = {**{c: Role.IMAGE for c in self.images if c in batch}, **resolved}
            self.targets = resolved
            return resolved
        t: dict[str, Role] = {}
        for c in ("image", *self.images):
            if c in batch and c not in t:
                t[c] = Role.IMAGE
        self.targets = t
        return t

    def __call__(self, batch: Batch) -> Batch:
        """Apply the ops to the batch's target columns.

        Args:
            batch: Column name to array; needs `batch["draw"]` (or `batch["position"]`).

        Returns:
            A new batch with the transformed columns.
        """
        return apply(batch, self.ops, self._targets(batch), salted(batch_draws(batch), self.salt))


class FollowCrops:
    """The map stage that moves spatial targets with the image decoder's crops and flips.

    A transform chain that opens with sizing transforms crops, resizes and mirrors the images inside
    the decoder, before the batch exists. This stage applies each sample's crop box and flip, as the
    engine reports them in `batch["crop"]` and `batch["flip"]`, to the batch's other spatial targets
    right after decoding: masks, depth and flow are resampled to the images' size (masks by nearest
    neighbour), and points, boxes and camera matrices are mapped. Image columns that are masks are
    sized by the decoder itself, by nearest neighbour; this stage checks that they drew the images'
    crops.

    Args:
        targets: `{column: role}` of the targets to move. Columns missing from a batch are skipped:
            a key that a later `.map` makes is already in the sized images' coordinates.
        image: The sized image column whose crops the targets follow.
        crop_key: The batch key of that column's crops (`"crop"`, or
            `forebay.keys.meta_of(column, ImageKey.CROP)` in a batch of several images); its flips
            are under the same prefix.
        masks: Image columns that are masks, sized by the decoder with the same crops.
    """

    def __init__(
        self, targets: Mapping[str, Role], image: str, crop_key: str, masks: Sequence[str] = ()
    ) -> None:
        self.targets, self.image, self.crop_key, self.masks = (
            dict(targets),
            image,
            crop_key,
            tuple(masks),
        )

    def with_targets(self, targets: Mapping[str, Role]) -> FollowCrops:
        """This stage with `targets` moved as well."""
        return FollowCrops({**self.targets, **targets}, self.image, self.crop_key, self.masks)

    def _native(
        self,
        columns: Mapping[str, tuple[int | None, str | None]],
        device: int,
        replaced: str | None = None,
    ) -> _forebay.DeliveryStage:
        """The stage for a delivery thread; `columns` says where each batch column is.

        `replaced`: the boxes the next stage, a mosaic, reads in host memory and replaces."""
        from forebay import _forebay

        ex = _exec((), device)
        assert ex is not None
        targets = [
            (_role(r), columns[c])
            for c, r in self.targets.items()
            if c in columns and c != replaced and r not in (Role.IMAGE, Role.NONE)
        ]
        host = [columns[c] for c in self.targets if c == replaced and c in columns]
        masks = [(m, columns[m]) for m in self.masks]
        return _forebay.DeliveryStage.follow_crops(ex, columns[self.image], masks, targets, host)

    def __call__(self, batch: Batch) -> Batch:
        """Move the batch's targets with its images' crops.

        Args:
            batch: A decoded batch with its crops (`crop_key`) and the image column.

        Returns:
            A new batch with the targets in the sized images' coordinates.

        Raises:
            ValueError: The engine reported no crops (the dataset records no image sizes), or a mask
                image column drew other crops than the images (the two are stored at different
                sizes).
        """
        from forebay._arrays import cuda_device, host_input, is_host, wrap_like
        from forebay.host import stage_pool

        prefix = self.crop_key[: -len("crop")]
        h, w = (int(s) for s in batch[self.image].shape[-2:])

        def zeroed() -> NDArray:
            # (on the output device: read only when a crop is missing or differs)
            valid = batch.get(Meta.VALID.value)
            if valid is None:
                return np.zeros(len(crop), bool)
            return ~np.asarray(valid.cpu() if hasattr(valid, "cpu") else valid, bool)

        # The lane's own array, read in place.
        crop = np.asarray(batch[self.crop_key], np.float32).reshape(-1, 4)
        missing = np.isnan(crop).any(1)
        if missing.any():
            # A zeroed image that was never read has no crop: the whole output moves nothing.
            unread = missing & zeroed()
            crop = np.where(unread[:, None], np.asarray((0, 0, w, h), np.float32), crop).astype(
                np.float32, copy=False
            )
            missing = missing & ~unread
        if missing.any():
            raise ValueError(
                f"transform: moving {', '.join(sorted(self.targets))} with the decoder's crops "
                "needs each image's width and height in the dataset: index the files with "
                "forebay.index.files, which records them"
            )
        flip_v = batch.get(prefix + "flip")
        # bool viewed as bytes: no copy.
        flip = (
            np.zeros(len(crop), np.uint8)
            if flip_v is None
            else np.asarray(flip_v).reshape(-1).view(np.uint8)
        )
        for m in self.masks:
            k = meta_of(m, ImageKey.CROP)
            if k not in batch:
                continue
            drawn = np.asarray(batch[k], np.float32).reshape(-1, 4)
            differs = (drawn != crop).any(1)
            if differs.any() and (differs & ~zeroed()).any():
                raise ValueError(
                    f"transform: mask column {m!r} drew other crops than {self.image!r}: a mask is "
                    "sized with its image only when both are stored at the same size"
                )
        live = [
            c for c in self.targets if c in batch and self.targets[c] not in (Role.IMAGE, Role.NONE)
        ]
        if not live:
            return batch
        pos = np.asarray(batch_draws(batch), np.int64)
        kw: dict[str, Any] = {"crops": crop, "flips": flip, "out": (h, w)}
        groups: dict[int | None, list[str]] = {}
        # One executor call per device: fields may stay on the host while tensors are on the GPU.
        for c in live:
            groups.setdefault(None if is_host(batch[c]) else cuda_device(batch[c]), []).append(c)
        moved: dict[str, DLPack] = {}
        for dev, cols in groups.items():
            roles = [(_role(self.targets[c]), batch[c]) for c in cols]
            if dev is not None:
                ex = _exec((), dev)
                if ex is None:
                    raise RuntimeError(
                        "transform: this forebay build has no CUDA geometric executor"
                    )
                outs: Sequence[DLPack] = ex.run(roles, pos, **kw)
            else:
                cx = _cpu_exec(())
                if cx is None:
                    raise RuntimeError(
                        "transform: this forebay build has no CPU geometric executor"
                    )
                outs = cx.run([(r, host_input(a)) for r, a in roles], pos, pool=stage_pool(), **kw)
            moved.update(zip(cols, outs))
        out = dict(batch)
        out.update({c: wrap_like(t, batch[c]) for c, t in moved.items()})
        return out
