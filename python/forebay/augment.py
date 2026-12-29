"""Photometric augmentation on the GPU, fused with the geometric resample in Triton kernels.

```python
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(
        forebay.Resize((256, 256)),
        forebay.RandomScale((1.0, 1.4)),
        forebay.RandomCrop(224),
        forebay.HFlip(0.5),
        forebay.ColorJitter(0.4, 0.4, 0.4, 0.1, p=0.8),
        forebay.RandomGrayscale(0.2),
        forebay.GaussianBlur(23, sigma=(0.1, 2.0), p=0.5),
        forebay.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        forebay.RandomErasing(0.25),
    )
)
```

One pass over `uint8 [B, 3, H, W]` (images) or `[B, T, 3, H, W]` (video: one draw per clip) writes
the float output: the geometric resample (forebay.geometric's RandomScale, RandomCrop and
flips, bilinear as grid_sample, no uint8 rounding in between), ColorJitter (brightness, contrast,
saturation, hue in a per-sample random order, as torchvision), RandomGrayscale, RandomGamma,
Grayscale, Normalize and RandomErasing, all per pixel in registers. Contrast blends with each
image's mean grey after the ops before it, so a first launch computes per-block partial sums (no
atomics: the result is bitwise reproducible). GaussianBlur is a neighbourhood op: with it the pass
stops after RandomGamma, two separable Triton passes blur (reflect padding, torchvision's kernel),
and a last pass runs the ops after it.

Semantics are torchvision.transforms.v2.functional's on float images (adjust_brightness,
adjust_contrast, adjust_saturation, adjust_hue, rgb_to_grayscale, adjust_gamma, gaussian_blur,
normalize, erase; RandomErasing's 10-attempt box draw), with forebay's draws: every random number
is a pure function of (the sample's draw key, op), like forebay.geometric, so
batches are the same for any rank layout, thread count or resume. `reference()` runs the same
draws through torchvision op by op (the correctness oracle: allclose to the fused path).

Ops apply in this order (pass them in it): geometric ops, ColorJitter, RandomGrayscale,
RandomGamma, GaussianBlur, RandomSolarize, Grayscale, Normalize, RandomErasing. Other spatial
targets of the batch (masks, depth, flow, points, boxes by forebay.kinds) get the geometric ops
through forebay.geometric with the same draws; photometric ops touch only the augmented columns.
"""

from __future__ import annotations


import math
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, TypeAlias, TypeVar, cast

import numpy as np
import numpy.typing as npt

from forebay._checks import (
    fields,
    fraction,
    not_negative,
    number,
    one_or_more,
    positive,
    positive_span,
    span_from_zero,
)
from forebay._once import once
from forebay._typing import F64, Array, Batch, NDArray
from forebay.options import DTypeArg, Dist, EraseMode, Role
from forebay.geometric import (
    GeometricOp,
    Geometric,
    HFlip,
    Params,
    RandomAffine,
    RandomCrop,
    RandomScale,
    VFlip,
    _targets_of,
)
from forebay.random import batch_draws, salted, uniform
from forebay.geometric import params_reference as _geometric_params_reference

if TYPE_CHECKING:
    import torch

    from forebay import _forebay

_GEOMETRIC = (RandomScale, RandomCrop, HFlip, VFlip, RandomAffine)


@dataclass(frozen=True)
class ColorJitter:
    """Randomly change the brightness, contrast, saturation and hue of images.

    It matches torchvision's `ColorJitter`.

    For brightness, contrast and saturation, a jitter of `x` draws a factor uniformly from
    `[max(0, 1 - x), 1 + x]`. Hue is shifted by a draw from `[-hue, hue]`. A jitter of 0 turns that
    adjustment off. With probability `p`, a sample is jittered, as with torchvision's `RandomApply`;
    only the augmented image columns change.

    Args:
        brightness: The brightness jitter.
        contrast: The contrast jitter. Each image is blended with its mean grey, as it is after the
            adjustments applied before contrast.
        saturation: The saturation jitter.
        hue: The largest hue shift, as a fraction of the colour wheel, in `[0, 0.5]`.
        p: The probability that a sample is jittered.
        random_order: Apply the four adjustments in a random order per sample, as torchvision does.
            With `False`, the order is brightness, contrast, saturation, hue.
        asymmetric: The probability that a sample's columns get independent draws. Otherwise every
            column of a sample gets the same jitter. RAFT's "asymmetric colour augmentation" uses
            0.2.
        same_in_sample: Under `Plan(units=forebay.RandomRows(...))`, the probability that all the
            images of a sample get the same jitter. Otherwise each image gets its own.

    Raises:
        ValueError: A jitter is negative, `hue` is not from 0 to 0.5, or `p`, `asymmetric` or
            `same_in_sample` not from 0 to 1.
    """

    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    hue: float = 0.0
    _: KW_ONLY
    p: float = 1.0
    random_order: bool = True
    asymmetric: float = 0.0
    same_in_sample: float = 0.0

    def __post_init__(self) -> None:
        fields(fraction, self, "p asymmetric same_in_sample")
        fields(not_negative, self, "brightness contrast saturation")
        if not 0 <= self.hue <= 0.5:
            raise ValueError(f"ColorJitter(hue=): from 0 to 0.5, not {self.hue}")


@dataclass(frozen=True)
class RandomGrayscale:
    """Convert images to grayscale while keeping three channels, as torchvision's `RandomGrayscale`.

    Args:
        p: The probability of converting a sample.
        same_in_sample: Under `Plan(units=forebay.RandomRows(...))`, the probability that all the
            images of a sample get the same choice. Otherwise each image gets its own. `ColorJitter`
            and this op decide it together: with equal probabilities, a sample shares both or
            neither.

    Raises:
        ValueError: `p` or `same_in_sample` is not from 0 to 1.
    """

    p: float = 0.1
    _: KW_ONLY
    same_in_sample: float = 0.0

    def __post_init__(self) -> None:
        fields(fraction, self, "p same_in_sample")


@dataclass(frozen=True)
class RandomGamma:
    """Apply gamma correction, `x ** gamma`, with probability `p`, as torchvision's `adjust_gamma`.

    Args:
        gamma: `(lo, hi)`, from which gamma is drawn uniformly. Or several ranges,
            `((lo, hi), ...)`: one range is picked uniformly, then gamma is drawn from it. STAR and
            RwSa use `((0.25, 1.0), (1.0, 4.0))`, which darkens and brightens equally often.
        p: The probability of correcting a sample.

    Raises:
        ValueError: `p` is not from 0 to 1, or a range is negative or reversed.

    Attributes:
        ranges: `gamma` as a list of `(lo, hi)` ranges.
    """

    gamma: tuple[float, float] | tuple[tuple[float, float], ...] = (0.8, 1.25)
    _: KW_ONLY
    p: float = 1.0

    def __post_init__(self) -> None:
        fields(fraction, self, "p")
        for r in self.ranges:
            span_from_zero(r, "RandomGamma(gamma=)")

    @property
    def ranges(self) -> list[tuple[float, float]]:
        """`gamma` as a list of `(lo, hi)` ranges."""
        g = self.gamma
        lo, hi = g[0], g[1]
        if not isinstance(lo, (tuple, list)) and not isinstance(hi, (tuple, list)):
            return [(float(lo), float(hi))]
        return [(float(a), float(b)) for a, b in cast("tuple[tuple[float, float], ...]", g)]


@dataclass(frozen=True)
class GaussianBlur:
    """Blur images with a Gaussian kernel with probability `p`, as torchvision's `GaussianBlur`.

    Borders use reflect padding.

    Args:
        kernel_size: The side of the kernel, in pixels. It must be odd.
        sigma: `(lo, hi)`, from which each sample's standard deviation is drawn uniformly.
        p: The probability of blurring a sample.

    Raises:
        ValueError: `kernel_size` is even, `p` is not from 0 to 1, or `sigma` is not positive or is
            reversed.
    """

    kernel_size: int = 23
    _: KW_ONLY
    sigma: tuple[float, float] = (0.1, 2.0)
    p: float = 0.5

    def __post_init__(self) -> None:
        fields(fraction, self, "p")
        fields(positive_span, self, "sigma")
        fields(one_or_more, self, "kernel_size")
        if self.kernel_size % 2 == 0:
            raise ValueError(f"GaussianBlur(kernel_size=): an odd number, not {self.kernel_size}")


@dataclass(frozen=True)
class BoxBlur:
    """Blur images with a `k x k` mean filter with probability `p`, as `cv2.blur` does.

    Borders use reflect-101 padding.

    Args:
        size: `(lo, hi)`: each sample's `k` is `floor(U[lo, hi])` pixels, and `k` below 2 means no
            blur. STAR and RwSa use `(0, 0.05 x the image side)`.
        p: The probability of blurring a sample.

    Raises:
        ValueError: `p` is not from 0 to 1, or `size` is negative or reversed.
    """

    size: tuple[float, float] = (0.0, 12.8)
    _: KW_ONLY
    p: float = 0.3

    def __post_init__(self) -> None:
        fields(fraction, self, "p")
        fields(span_from_zero, self, "size")


@dataclass(frozen=True)
class RandomSolarize:
    """Invert the bright values of an image with probability `p`, as torchvision's `RandomSolarize`.

    Each channel value of at least `threshold` becomes its inverse, `255 - v` on the 0 to 255 scale.
    It runs after any blur and before `RandomNoise` and `Normalize`. The transforms before it do not
    round to whole levels, so a value they leave next to the threshold may fall on the other side of
    it than in a chain of `uint8` images.

    Args:
        threshold: The lowest value to invert, from 0 to 255. `0` inverts every value.
        p: The probability of solarizing a sample.

    Raises:
        ValueError: `threshold` is not from 0 to 255, or `p` not from 0 to 1.
    """

    threshold: float = 128
    _: KW_ONLY
    p: float = 0.5

    def __post_init__(self) -> None:
        fields(fraction, self, "p")
        if not 0 <= self.threshold <= 255:
            raise ValueError(f"RandomSolarize(threshold={self.threshold}): a level from 0 to 255")


@dataclass(frozen=True)
class RandomNoise:
    """Add noise to every pixel with probability `p`.

    With `Dist.UNIFORM`, the image is blended with uniform noise of 256 levels,
    `(1 - alpha) x + alpha n`, which is STAR's and RwSa's "noise fusion". With `Dist.NORMAL`,
    `alpha x N(0, 1)` is added. The result is clamped to `[0, 1]`. The noise is applied after any
    blur and before `Normalize`. It is keyed by the sample's draw key, so a resumed run repeats it.

    Args:
        alpha: `(lo, hi)`, from which each sample's strength is drawn uniformly. STAR and RwSa use
            `(0, 0.5)`.
        p: The probability of adding noise to a sample.
        dist: The [`forebay.Dist`][forebay.Dist]: `UNIFORM` blends, `NORMAL` adds.

    Raises:
        TypeError: `dist` is a string rather than a `forebay.Dist`.
        ValueError: `p` is not from 0 to 1, or `alpha` is negative or reversed.
    """

    alpha: tuple[float, float] = (0.0, 0.5)
    _: KW_ONLY
    p: float = 0.2
    dist: Dist = Dist.UNIFORM

    def __post_init__(self) -> None:
        fields(fraction, self, "p")
        fields(span_from_zero, self, "alpha")
        object.__setattr__(self, "dist", Dist.of(self.dist, "RandomNoise(dist=)"))


@dataclass(frozen=True)
class Grayscale:
    """Convert images to one grey channel, as torchvision's `Grayscale`.

    The images leave the chain as `[B, 1, H, W]`, or `[B, T, 1, H, W]` for clips. `Grayscale` comes
    after the colour and noise transforms, which work on three channels, and before `Normalize`,
    which then takes one mean and one standard deviation:

    ```python
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(
        forebay.RandomResizedCrop(224),
        forebay.ColorJitter(0.4, 0.4),
        forebay.Grayscale(),
        forebay.Normalize((0.5,), (0.5,)),
    )
    ```

    The grey level is `0.2989 R + 0.587 G + 0.114 B`. To read images as one channel without colour
    transforms, use `forebay.Image(pixels=forebay.Pixels(channels=1))`. `RandomGrayscale` converts
    some of the samples and keeps three channels.
    """


@dataclass(frozen=True)
class Normalize:
    """Normalise `[0, 1]` floats per channel as `(x - mean) / std`, as torchvision's `normalize`.

    Args:
        mean: The mean of each channel, on the `[0, 1]` scale by default (or the scaled units when
            `scale` is given): three, in RGB order, for RGB images, one after `Grayscale`, or one
            per channel for images read with `forebay.Pixels`.
        std: The standard deviation of each channel, in the same order.
        bgr: Write the channels in BGR order, for models trained on images loaded with OpenCV.
        scale: Factor multiplying raw pixel values before subtracting `mean` and dividing by `std`.
            `None` divides integer pixels by their maximum (`255` for `uint8`, `65535` for
            `uint16`) and leaves floats unscaled. Pass `scale=1.0` for raw digital-number stats
            (e.g. Sentinel-2 `uint16` bands).

    Raises:
        TypeError: `mean` or `std` is a single number.
        ValueError: A `std` or `scale` is 0, negative or not finite, a `mean` is not finite, or
            the two differ in length.
    """

    mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    std: tuple[float, ...] = (0.229, 0.224, 0.225)
    _: KW_ONLY
    bgr: bool = False
    scale: float | None = None

    def __post_init__(self) -> None:
        given: dict[str, object] = {"mean": self.mean, "std": self.std}
        for name, x in given.items():
            if isinstance(x, (int, float)):
                raise TypeError(
                    f"Normalize({name}=): one number per channel, such as ({x}, {x}, {x}), not {x}"
                )
        for v in self.std:
            positive(v, "Normalize(std=)")
        if self.scale is not None:
            positive(self.scale, "Normalize(scale=)")
        for v in self.mean:
            number(v, "Normalize(mean=)")
            if not np.isfinite(v):
                raise ValueError(f"Normalize(mean=): finite numbers, not {self.mean}")
        if len(self.mean) != len(self.std):
            raise ValueError(
                f"Normalize: one mean and one std per channel, not {len(self.mean)} and "
                f"{len(self.std)}"
            )


@dataclass(frozen=True)
class RandomErasing:
    """Erase a random box in each image, as torchvision's and timm's `RandomErasing`.

    The box is erased after `Normalize`, so it is filled in normalised units. With probability `p`,
    Forebay draws a box whose area is a uniform fraction `scale` of the image and whose aspect ratio
    is log-uniform in `ratio`, making up to 10 attempts to fit it in the image. The fill depends on
    `mode`:

    - `forebay.EraseMode.CONST` fills the box with `value`;
    - `RAND` fills it with one colour drawn from `N(0, 1)`, as timm's `'rand'` mode;
    - `PIXEL` fills each pixel and channel with noise from `N(0, 1)`, as timm's `'pixel'` mode.

    timm's `create_transform` default is
    `RandomErasing(0.25, (0.02, 1/3), (0.3, 1/0.3), mode=forebay.EraseMode.PIXEL)`. The noise is
    keyed by the sample's draw key, so a resumed run repeats it.

    Args:
        p: The probability of erasing a box in a sample.
        scale: `(lo, hi)`: the box's area as a fraction of the image, drawn uniformly.
        ratio: `(lo, hi)`: the box's aspect ratio, width over height, drawn log-uniformly.
        value: The fill for `mode=CONST`, in the output's units (normalised after `Normalize`). One
            number, or one per channel. After `Grayscale`, one number.
        mode: The [`forebay.EraseMode`][forebay.EraseMode] of the fill.

    Raises:
        TypeError: `mode` is a string rather than a `forebay.EraseMode`.
        ValueError: `p` is not from 0 to 1, or `scale` or `ratio` is negative or reversed.
    """

    p: float = 0.5
    _: KW_ONLY
    scale: tuple[float, float] = (0.02, 0.33)
    ratio: tuple[float, float] = (0.3, 3.3)
    value: float | tuple[float, ...] = 0.0
    mode: EraseMode = EraseMode.CONST

    def __post_init__(self) -> None:
        fields(fraction, self, "p")
        fields(span_from_zero, self, "scale")
        fields(positive_span, self, "ratio")
        object.__setattr__(self, "mode", EraseMode.of(self.mode, "RandomErasing(mode=)"))


def _per_channel(v: float | Sequence[float]) -> list[float]:
    """A number (all three channels) or one value per channel, as three floats."""
    return [float(v)] * 3 if isinstance(v, (int, float, np.number)) else [float(x) for x in v]


@dataclass(frozen=True)
class Occlude:
    """Cover random boxes in each image, as the last augmentation.

    With probability `p`, a sample gets between `count[0]` and `count[1]` boxes. Each box's height
    is drawn uniformly from `[size[0], size[1])`, in pixels, or as a fraction of the image's height
    with `relative=True`. Its width is drawn the same way and independently, unless `aspect_jitter`
    is set; then the width is the height's value plus a uniform draw from
    `[-aspect_jitter, aspect_jitter]`, which keeps boxes close to square. A box is placed by a
    uniform top-left corner, or by a uniform centre with `centered=True`, and clipped at the image's
    edges. It is filled with the image's mean colour, or with `fill`.

    RAFT's eraser is `Occlude(0.5, (1, 2), (50, 100), columns=("img2",))`. STAR's and RwSa's
    occlusion is
    `Occlude(0.4, (1, 1), (0.1, 0.4), relative=True, aspect_jitter=0.1, centered=True, fill=0)`.

    Args:
        p: The probability of occluding a sample.
        count: `(lo, hi)`: the number of boxes, a uniform integer from `lo` to `hi` inclusive.
        size: `(lo, hi)`: the box height, and the width unless `aspect_jitter` is set. In pixels, or
            as a fraction of the image's side with `relative=True`.
        columns: The augmented columns to occlude. `None` occludes all of them.
        relative: Read `size` as a fraction of the image's height for heights and of its width for
            widths.
        aspect_jitter: The largest difference between a box's width and its height, in the units of
            `size`. `None` draws the width independently.
        centered: Place each box by its center rather than its top-left corner.
        fill: A constant fill in the input's 0 to 255 units, passed through `Normalize` when there
            is one, so `0` is black. One number, or one per channel (one after `Grayscale`).
            `None` fills with the image's mean colour.

    Raises:
        ValueError: `p` is not from 0 to 1.

    Attributes:
        fill3: `fill` as three per-channel floats, or `None`.
    """

    p: float = 0.5
    _: KW_ONLY
    count: tuple[int, int] = (1, 2)
    size: tuple[float, float] = (50, 100)
    columns: tuple[str, ...] | None = None
    relative: bool = False
    aspect_jitter: float | None = None
    centered: bool = False
    fill: float | tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        fields(fraction, self, "p")
        fields(span_from_zero, self, "count size")

    @property
    def fill3(self) -> list[float] | None:
        """`fill` as three per-channel floats, or `None` (the mean colour)."""
        f = self.fill
        return None if f is None else _per_channel(f)


from forebay.randaugment import GEOMETRIC, RandAugment  # noqa: E402

#: Every op `Pipeline.transform` takes.
AugOp: TypeAlias = (
    RandomScale
    | RandomCrop
    | HFlip
    | VFlip
    | RandomAffine
    | RandAugment
    | ColorJitter
    | RandomGrayscale
    | RandomGamma
    | GaussianBlur
    | BoxBlur
    | RandomSolarize
    | RandomNoise
    | Grayscale
    | Normalize
    | RandomErasing
    | Occlude
)
_Op = TypeVar("_Op")

_ORDER: tuple[tuple[type, ...], ...] = (
    _GEOMETRIC,
    (RandAugment,),
    (ColorJitter,),
    (RandomGrayscale,),
    (RandomGamma,),
    (GaussianBlur, BoxBlur),
    (RandomSolarize,),
    (RandomNoise,),
    (Grayscale,),
    (Normalize,),
    (RandomErasing,),
    (Occlude,),
)
# Draw op ids (forebay.geometric uses 1-4).
from forebay._forebay import DrawOp as _D  # noqa: E402

_OP_CJ, _OP_GRAY, _OP_GAMMA, _OP_BLUR, _OP_ERASE, _OP_OCCLUDE = (
    int(_D.ColorJitter),
    int(_D.Grayscale),
    int(_D.Gamma),
    int(_D.Blur),
    int(_D.Erase),
    int(_D.Occlude),
)
_OP_BOX, _OP_NOISE, _OP_SOLARIZE = int(_D.BoxBlur), int(_D.Noise), int(_D.Solarize)
_OP_SHARED = int(_D.Shared)
#: Draw-op offset of column k's own ColorJitter draws (asymmetric).
_COLUMN_SALT = 1000
#: ColorJitter op codes in the order table (4: not applied).
_B, _C, _S, _H, _NONE = 0, 1, 2, 3, 4


def _not_a_transform(o: object) -> str:
    """The message for something passed to `.transform` that is not one of forebay's transforms."""
    if isinstance(o, (list, tuple)):
        return "transform: pass the transforms one by one, .transform(a, b), not in a list"
    if isinstance(o, type):
        return f"transform: {o.__name__} is a class: pass an instance, {o.__name__}(...)"
    return (
        f"transform: {o!r} is not a forebay transform (forebay.HFlip(), forebay.Normalize(...), "
        "...). Run a function of the batch with .map(fn), and one of each sample with a "
        "forebay.Python(fn) source"
    )


def _check(ops: Sequence[AugOp]) -> None:
    rank: list[int] = []
    for o in ops:
        r = next((i for i, ts in enumerate(_ORDER) if isinstance(o, ts)), None)
        if r is None:
            raise TypeError(_not_a_transform(o))
        rank.append(r)
    if rank != sorted(rank):
        raise ValueError(
            "augment: ops apply in the order geometric, RandAugment, ColorJitter, RandomGrayscale, "
            "RandomGamma, GaussianBlur / BoxBlur, RandomSolarize, RandomNoise, Grayscale, "
            "Normalize, RandomErasing, Occlude; pass them in that order"
        )
    for ts in _ORDER[1:]:
        if sum(isinstance(o, ts) for o in ops) > 1:
            raise ValueError(f"augment: at most one {' / '.join(t.__name__ for t in ts)}")
    for o in ops:
        if isinstance(o, RandomGamma) and not o.ranges:
            raise ValueError("RandomGamma: at least one (lo, hi) range")
    _check_channels(ops)
    if any(isinstance(o, RandAugment) for o in ops) and any(isinstance(o, _GEOMETRIC) for o in ops):
        raise ValueError(
            "augment: RandAugment works on the engine's uint8 output; do the crop / flip in the "
            "image engine (timm: RandomResizedCrop + flip, then RandAugment), "
            "not augment's geometric ops"
        )


def _check_channels(ops: Sequence[AugOp]) -> None:
    """Whether the settings given per channel have as many values as the output has channels."""
    mono = _one(ops, Grayscale) is not None
    nm, er, oc = _one(ops, Normalize), _one(ops, RandomErasing), _one(ops, Occlude)
    if nm is not None and len(nm.mean) != (1 if mono else 3):
        raise ValueError(
            f"Normalize: Grayscale leaves one channel, so it takes one mean and one std, such as "
            f"Normalize((0.5,), (0.5,)), not {len(nm.mean)}"
            if mono
            else f"Normalize: RGB images take three means and stds, not {len(nm.mean)}. For one "
            "grey channel, put forebay.Grayscale() before it"
        )
    if not mono:
        return
    if nm is not None and nm.bgr:
        raise ValueError("Normalize(bgr=True): Grayscale leaves one channel, which has no order")
    given = {
        "RandomErasing(value=)": None if er is None else er.value,
        "Occlude(fill=)": None if oc is None else oc.fill,
    }
    for name, v in given.items():
        if isinstance(v, (tuple, list)):
            raise ValueError(f"{name}: one number after Grayscale, which leaves one channel: {v}")


def _one(ops: Iterable[AugOp], t: type[_Op]) -> _Op | None:
    return next((o for o in ops if isinstance(o, t)), None)


def _channels3(v: Sequence[float]) -> list[float]:
    """One value per channel as the kernels' three (Grayscale's one, repeated)."""
    return [float(x) for x in (tuple(v) * 3 if len(v) == 1 else v)]


def _native_aug(ops: Sequence[AugOp]) -> _forebay.AugSpec:
    """The photometric ops as forebay_plan::augment's spec (forebay._forebay.AugSpec, in Rust)."""
    from forebay import _forebay as F

    f2: Callable[[Sequence[float]], tuple[float, float]] = lambda v: (float(v[0]), float(v[1]))  # noqa: E731
    cj, gr, gm = _one(ops, ColorJitter), _one(ops, RandomGrayscale), _one(ops, RandomGamma)
    bl, er, oc, nm = (
        _one(ops, GaussianBlur),
        _one(ops, RandomErasing),
        _one(ops, Occlude),
        _one(ops, Normalize),
    )
    bb, nz, so = _one(ops, BoxBlur), _one(ops, RandomNoise), _one(ops, RandomSolarize)
    return F.AugSpec(
        jitter=None
        if cj is None
        else F.Jitter(
            brightness=float(cj.brightness),
            contrast=float(cj.contrast),
            saturation=float(cj.saturation),
            hue=float(cj.hue),
            p=float(cj.p),
            random_order=bool(cj.random_order),
            asymmetric=float(cj.asymmetric),
            same_in_sample=float(cj.same_in_sample),
        ),
        gray=None if gr is None else F.Gray(p=float(gr.p), same_in_sample=float(gr.same_in_sample)),
        gamma=None if gm is None else F.Gamma(gamma=gm.ranges, p=float(gm.p)),
        blur=None
        if bl is None
        else F.Blur(sigma=f2(bl.sigma), p=float(bl.p), kernel_size=int(bl.kernel_size)),
        box_blur=None if bb is None else F.BoxBlur(size=f2(bb.size), p=float(bb.p)),
        solarize=None if so is None else F.Solarize(threshold=so.threshold / 255, p=float(so.p)),
        noise=None
        if nz is None
        else F.Noise(
            alpha=f2(nz.alpha), p=float(nz.p), dist=getattr(F.NoiseDist, nz.dist.value.capitalize())
        ),
        erase=None
        if er is None
        else F.Erase(
            p=float(er.p),
            scale=f2(er.scale),
            ratio=f2(er.ratio),
            mode=getattr(F.EraseMode, er.mode.value.capitalize()),
            value=_value3(er),
        ),
        occlude=None
        if oc is None
        else F.Occlude(
            p=float(oc.p),
            count=(int(oc.count[0]), int(oc.count[1])),
            size=f2(oc.size),
            relative=bool(oc.relative),
            aspect_jitter=None if oc.aspect_jitter is None else float(oc.aspect_jitter),
            centred=bool(oc.centered),
            fill=oc.fill3,
        ),
        normalize=None
        if nm is None
        else F.Normalize(
            mean=_channels3(
                nm.mean if nm.scale is None else tuple(m / (255.0 * nm.scale) for m in nm.mean)
            ),
            std=_channels3(
                nm.std if nm.scale is None else tuple(s / (255.0 * nm.scale) for s in nm.std)
            ),
            bgr=bool(nm.bgr),
        ),
        mono=_one(ops, Grayscale) is not None,
    )


def params(
    ops: Sequence[AugOp],
    draw_keys: Sequence[int] | NDArray,
    H: int,
    W: int,
    column: int = 0,
    rows: int = 1,
) -> Params:
    """Make every draw, per sample, in Rust (`forebay_plan::augment`).

    One call per batch with the GIL released; `params_reference` is the same draws in Python.

    Args:
        ops: Augment ops, in the order `Pipeline.transform` requires.
        draw_keys: Each sample's draw key (`batch["draw"]`).
        H: Input height in pixels.
        W: Input width in pixels.
        column: Which augmented column (`ColorJitter(asymmetric=)` gives columns > 0 their own
            jitter draws).
        rows: Every `rows` keys in turn are one sample's (`same_in_sample=`).

    Returns:
        The draws by name, as `params_reference` (`geometric`: the geometric params or `None`).

    Raises:
        TypeError: An unknown op.
        ValueError: Ops out of order, duplicated, or with invalid options.
    """
    from forebay import _forebay
    from forebay.geometric import _from_native, _native_geo

    _check(ops)
    pos = np.asarray(draw_keys, np.int64).reshape(-1)
    gops = [o for o in ops if isinstance(o, _GEOMETRIC)]
    d = _from_native(
        _forebay.augment_draws(
            _native_geo(gops) if gops else [],
            _native_aug(ops),
            pos,
            int(H),
            int(W),
            int(column),
            int(rows),
        )
    )
    keys = (
        "sx",
        "sy",
        "fx",
        "fy",
        "sh",
        "sw",
        "y0",
        "x0",
        "ch",
        "cw",
        "crop",
        "affine_inv",
        "inv",
        "fwd",
        "fill",
        "affine",
        "between",
    )
    g: Params | None
    if gops:
        g = {k: d.pop(k) for k in keys}
        g["ch"], g["cw"] = int(g["ch"]), int(g["cw"])
    else:
        g = None
    ch, cw = (g["ch"], g["cw"]) if g is not None else (H, W)
    return dict(geometric=g, ch=int(ch), cw=int(cw), **d)


def params_reference(
    ops: Sequence[AugOp],
    draw_keys: Sequence[int] | NDArray,
    H: int,
    W: int,
    column: int = 0,
    rows: int = 1,
) -> Params:
    """Make `params` in Python (numpy).

    Returns `geometric` ([`forebay.geometric.params_reference`][forebay.geometric.params_reference],
    or `None`), ColorJitter factors `[n, 4]` and order codes `[n, 4]`, grayscale `[n]`, gamma
    `[n]`, blur on / sigma `[n]`, solarize threshold `[n]` (2: none), erase box
    `[n, 4]` (i, j, h, w; h = 0: none), occlusion boxes, output size `(ch, cw)`.

    Args:
        ops: Augment ops, in the order `Pipeline.transform` requires.
        draw_keys: Each sample's draw key (`batch["draw"]`).
        H: Input height in pixels.
        W: Input width in pixels.
        column: Which augmented column (`ColorJitter(asymmetric=)` gives columns > 0 their own
            jitter draws).
        rows: Every `rows` keys in turn are one sample's (`same_in_sample=`).

    Returns:
        The draws by name.

    Raises:
        TypeError: An unknown op.
        ValueError: Ops out of order, duplicated, or with invalid options.
    """
    _check(ops)
    pos = np.asarray(draw_keys, np.int64)
    n = len(pos)
    u: Callable[[int, int], F64] = lambda op, k: uniform(pos, op, k)  # noqa: E731
    first = pos[np.arange(n) - np.arange(n) % rows]

    def shared(op: ColorJitter | RandomGrayscale) -> NDArray:
        # The keys of the op's draws: a sample's rows that share them take its first row's.
        return np.where(uniform(first, _OP_SHARED, 0) < op.same_in_sample, first, pos)

    geo = [o for o in ops if isinstance(o, _GEOMETRIC)]
    g = _geometric_params_reference(geo, pos, H, W) if geo else None
    ch, cw = (g["ch"], g["cw"]) if g is not None else (H, W)
    out: Params = dict(geometric=g, ch=int(ch), cw=int(cw))
    cj = _one(ops, ColorJitter)
    fac = np.ones((n, 4))
    order = np.full((n, 4), _NONE, np.int32)
    if cj is not None:
        # Asymmetric samples: column k draws from its own op ids (the decision is shared).
        cpos = shared(cj)
        own = (
            (uniform(cpos, _OP_CJ, 15) < cj.asymmetric)
            if column > 0 and cj.asymmetric > 0
            else np.zeros(n, bool)
        )

        def ucj(k: int) -> F64:
            return np.where(
                own, uniform(cpos, _OP_CJ + _COLUMN_SALT * column, k), uniform(cpos, _OP_CJ, k)
            )

        on = ucj(0) < cj.p
        for k, x in enumerate((cj.brightness, cj.contrast, cj.saturation)):
            lo, hi = max(0.0, 1 - x), 1 + x
            fac[:, k] = lo + (hi - lo) * ucj(1 + k)
        fac[:, 3] = -cj.hue + 2 * cj.hue * ucj(4)
        if cj.random_order:
            perm = np.argsort(np.stack([ucj(5 + k) for k in range(4)], 1), axis=1, kind="stable")
        else:
            perm = np.tile(np.arange(4), (n, 1))
        active = np.array([cj.brightness > 0, cj.contrast > 0, cj.saturation > 0, cj.hue > 0])
        order = np.where(active[perm] & on[:, None], perm, _NONE).astype(np.int32)
    out.update(cj_factors=fac, cj_order=order)
    gr = _one(ops, RandomGrayscale)
    out["gray"] = (uniform(shared(gr), _OP_GRAY, 0) < gr.p) if gr is not None else np.zeros(n, bool)
    gm = _one(ops, RandomGamma)
    if gm is not None:
        rs = np.asarray(gm.ranges)
        pick = (
            np.minimum((u(_OP_GAMMA, 2) * len(rs)).astype(np.int64), len(rs) - 1)
            if len(rs) > 1
            else np.zeros(n, int)
        )
        glo, ghi = rs[pick, 0], rs[pick, 1]
        out["gamma"] = np.where(u(_OP_GAMMA, 0) < gm.p, glo + (ghi - glo) * u(_OP_GAMMA, 1), 1.0)
    else:
        out["gamma"] = np.ones(n)
    bl, bb = _one(ops, GaussianBlur), _one(ops, BoxBlur)
    out["blur_on"], out["sigma"], out["ksize"] = np.zeros(n, bool), np.ones(n), np.ones(n, np.int32)
    if bl is not None:
        out["blur_on"] = u(_OP_BLUR, 0) < bl.p
        out["sigma"] = bl.sigma[0] + (bl.sigma[1] - bl.sigma[0]) * u(_OP_BLUR, 1)
        out["ksize"][:] = bl.kernel_size
    elif bb is not None:
        bk = np.floor(bb.size[0] + (bb.size[1] - bb.size[0]) * u(_OP_BOX, 1)).astype(np.int32)
        out["blur_on"] = (u(_OP_BOX, 0) < bb.p) & (bk > 1)
        out["ksize"] = np.where(out["blur_on"], bk, 1).astype(np.int32)
    so = _one(ops, RandomSolarize)
    # (above every value: not solarized)
    out["solarize"] = np.full(n, 2.0)
    if so is not None:
        out["solarize"][u(_OP_SOLARIZE, 0) < so.p] = so.threshold / 255
    nz = _one(ops, RandomNoise)
    out["noise_alpha"], out["noise_key"] = np.zeros(n), np.zeros(n, np.int64)
    if nz is not None:
        out["noise_alpha"] = np.where(
            u(_OP_NOISE, 0) < nz.p, nz.alpha[0] + (nz.alpha[1] - nz.alpha[0]) * u(_OP_NOISE, 1), 0.0
        )
        out["noise_key"] = np.floor(u(_OP_NOISE, 2) * 2.0**32).astype(np.int64)
    er = _one(ops, RandomErasing)
    box = np.zeros((n, 4), np.int64)
    if er is not None:
        area = ch * cw
        lr = (math.log(er.ratio[0]), math.log(er.ratio[1]))
        # Not applied: nothing to find.
        done = ~(u(_OP_ERASE, 0) < er.p)
        for t in range(10):
            ea = area * (er.scale[0] + (er.scale[1] - er.scale[0]) * u(_OP_ERASE, 1 + 4 * t))
            ar = np.exp(lr[0] + (lr[1] - lr[0]) * u(_OP_ERASE, 2 + 4 * t))
            h = np.rint(np.sqrt(ea * ar)).astype(np.int64)
            w = np.rint(np.sqrt(ea / ar)).astype(np.int64)
            ok = ~done & (h < ch) & (w < cw)
            i = np.floor(u(_OP_ERASE, 3 + 4 * t) * (ch - h + 1)).astype(np.int64)
            j = np.floor(u(_OP_ERASE, 4 + 4 * t) * (cw - w + 1)).astype(np.int64)
            box[ok] = np.stack([i, j, h, w], 1)[ok]
            done |= ok
    out["erase"] = box
    # Fill: a colour per sample (const / rand) or per-pixel noise from a key (pixel).
    ev = np.zeros((n, 3))
    key = np.zeros(n, np.int64)
    if er is not None:
        if er.mode is EraseMode.CONST:
            ev[:] = _value3(er)
        elif er.mode is EraseMode.RAND:
            for c in range(3):
                u1, u2 = np.maximum(u(_OP_ERASE, 60 + 2 * c), 1e-300), u(_OP_ERASE, 61 + 2 * c)
                ev[:, c] = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
        key = np.floor(u(_OP_ERASE, 59) * 2.0**32).astype(np.int64)
    out["erase_value"], out["erase_key"] = ev, key
    oc = _one(ops, Occlude)
    # Boxes as y0, x0, h, w; h 0 means none.
    boxes = np.zeros((n, max(oc.count) if oc is not None else 0, 4), np.int64)
    if oc is not None:
        on = u(_OP_OCCLUDE, 0) < oc.p
        cnt = oc.count[0] + np.floor(u(_OP_OCCLUDE, 1) * (oc.count[1] - oc.count[0] + 1)).astype(
            np.int64
        )
        s0, s1 = float(oc.size[0]), float(oc.size[1])
        for t in range(boxes.shape[1]):
            px = np.floor(u(_OP_OCCLUDE, 2 + 4 * t) * cw).astype(np.int64)
            py = np.floor(u(_OP_OCCLUDE, 3 + 4 * t) * ch).astype(np.int64)
            ux, uy = u(_OP_OCCLUDE, 4 + 4 * t), u(_OP_OCCLUDE, 5 + 4 * t)
            aj = oc.aspect_jitter
            if oc.relative:
                fy = s0 + (s1 - s0) * uy
                fx = fy - aj + 2 * aj * ux if aj is not None else s0 + (s1 - s0) * ux
                dy, dx = (
                    np.floor(fy * ch).astype(np.int64),
                    np.floor(np.maximum(fx, 0) * cw).astype(np.int64),
                )
            else:
                dy = int(s0) + np.floor(uy * (s1 - s0)).astype(np.int64)
                dx = (
                    np.maximum(np.floor(dy - aj + 2 * aj * ux), 0).astype(np.int64)
                    if aj is not None
                    else int(s0) + np.floor(ux * (s1 - s0)).astype(np.int64)
                )
            y0, x0 = (py - dy // 2, px - dx // 2) if oc.centered else (py, px)
            use = on & (t < cnt) & (dy > 0) & (dx > 0)
            boxes[:, t] = np.where(use[:, None], np.stack([y0, x0, dy, dx], 1), 0)
    out["occlude"] = boxes
    return out


def _occlude_fill(ops: Iterable[AugOp]) -> F64 | None:
    """Occlude's constant fill in output units and order (None: the mean colour)."""
    oc, nm = _one(ops, Occlude), _one(ops, Normalize)
    if oc is None or oc.fill3 is None:
        return None
    v = np.asarray(oc.fill3) / 255.0
    if nm is not None:
        v = (v - np.asarray(nm.mean)) / np.asarray(nm.std)
        if nm.bgr:
            v = v[::-1]
    return v if _one(ops, Grayscale) is None else v[:1]


def _occlude_reference(
    y: torch.Tensor, boxes: NDArray, frames: int = 1, fill: npt.ArrayLike | None = None
) -> torch.Tensor:
    """Fill each image's boxes in place.

    Boxes are `[n, k, 4]` (y0, x0, h, w; clipped), filled with the image's mean colour (per
    channel) or `fill` (output units); a clip's frames share its sample's boxes.
    """
    import torch

    if boxes.size == 0 or not (boxes[..., 2] > 0).any():
        return y
    # [N, C], taken before any box is filled (as RAFT does).
    mean = y.float().mean(dim=(2, 3))
    if fill is not None:
        mean = torch.as_tensor(np.asarray(fill, np.float32), device=y.device).expand_as(mean)
    H, W = y.shape[2], y.shape[3]
    for i in range(y.shape[0]):
        for y0, x0, h, w in boxes[i // frames]:
            if h > 0:
                y[i, :, max(y0, 0) : min(y0 + h, H), max(x0, 0) : min(x0 + w, W)] = mean[i].to(
                    y.dtype
                )[:, None, None]
    return y


def _box_blur_reference(img: torch.Tensor, k: int) -> torch.Tensor:
    """cv2.blur(k x k) on [C, H, W] float: reflect-101 borders, tap j at offset j - k // 2."""
    import torch
    import torch.nn.functional as F

    lo, hi = k // 2, k - 1 - k // 2
    x = F.pad(img[None], (lo, hi, lo, hi), mode="reflect")
    w = torch.ones(img.shape[0], 1, 1, k, device=img.device, dtype=img.dtype) / k
    x = F.conv2d(x, w, groups=img.shape[0])
    x = F.conv2d(x, w.transpose(2, 3), groups=img.shape[0])
    return x[0]


def _uniform_noise_ref(key: int, idx: torch.Tensor) -> torch.Tensor:
    """The kernel's uniform noise: 256 levels in [0, 1]."""
    import torch

    u = (_h32_ref(key ^ _h32_ref(idx.to(torch.int64))) >> 8).to(torch.float32) * (1.0 / 16777216.0)
    return torch.floor(u * 256.0) * (1.0 / 255.0)


def _h32_ref(x: torch.Tensor) -> torch.Tensor:
    """lowbias32 on int64 tensors holding uint32 values (the kernel's _h32)."""
    M = 0xFFFFFFFF
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & M
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & M
    return x ^ (x >> 16)


def _noise_ref(key: int, idx: torch.Tensor) -> torch.Tensor:
    """N(0, 1) per index (Box-Muller of two hashed uniforms), as the kernel's _normal."""
    import torch

    i = idx.to(torch.int64) * 2
    a = _h32_ref(key ^ _h32_ref(i))
    b = _h32_ref(key ^ _h32_ref(i + 1))
    u1 = ((a >> 8).to(torch.float32) + 0.5) * (1.0 / 16777216.0)
    u2 = (b >> 8).to(torch.float32) * (1.0 / 16777216.0)
    return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(6.283185307179586 * u2)


def _value3(er: RandomErasing) -> list[float]:
    return _per_channel(er.value)


# Reference: torchvision op by op (the oracle).


def _resample_float(x: torch.Tensor, g: Params | None, T: int, dev: torch.device) -> torch.Tensor:
    """Resample `x` uint8, or float in [0, 1], [N, 3, H, W] to float [N, 3, ch, cw] in [0, 1].

    Bilinear, as forebay.geometric, without its uint8 rounding.
    """
    import torch
    import torch.nn.functional as F

    from forebay.geometric import _grid

    xf = x.float() if x.is_floating_point() else x.float() / 255
    if g is None:
        return xf
    grid, inside = _grid(g, dev, x.shape[2], x.shape[3], with_mask=True)
    y = F.grid_sample(xf, grid.repeat_interleave(T, 0), mode="bilinear", align_corners=False)
    if g["affine"]:
        from forebay.geometric import to_device

        fill = to_device(np.asarray(g["fill"], np.float32), dev) / 255
        y = torch.where(inside.repeat_interleave(T, 0)[:, None], y, fill[None, :, None, None])
    return y


def reference(
    x: torch.Tensor,
    ops: Sequence[AugOp],
    draw_keys: Sequence[int] | NDArray,
    frames: int = 1,
    column: int = 0,
    occlude: bool = True,
    rows: int = 1,
) -> torch.Tensor:
    """Augment a batch with `torchvision.transforms.v2.functional`, per sample, with the same draws.

    The correctness oracle of [`fused`][forebay.augment.fused].

    Args:
        x: `uint8`, or `float32` in [0, 1], `[N, 3, H, W]`, `N = len(draw_keys) x frames`.
        ops: Augment ops, in the order `Pipeline.transform` requires.
        draw_keys: Each sample's draw key (`batch["draw"]`).
        frames: Frames per sample (a clip's frames share its draws).
        column: As in [`params`][forebay.augment.params].
        occlude: Apply `Occlude`, if any.
        rows: As in [`params`][forebay.augment.params].

    Returns:
        The augmented float32 batch `[N, 3, ch, cw]`, or `[N, 1, ch, cw]` with `Grayscale`.
    """
    import torch
    import torchvision.transforms.v2.functional as TF

    N, _, H, W = x.shape
    ra = _one(ops, RandAugment)
    # RandAugment runs on uint8, op by op (PIL semantics), before the float photometric ops.
    if ra is not None:
        from forebay.randaugment import apply_reference as ra_apply

        x = ra_apply(x, ra, draw_keys, frames)
    pr = params(ops, draw_keys, H, W, column, rows)
    y = _resample_float(x, pr["geometric"], frames, x.device)
    nm, er, bl = _one(ops, Normalize), _one(ops, RandomErasing), _one(ops, GaussianBlur)
    bb, nz = _one(ops, BoxBlur), _one(ops, RandomNoise)
    mono = _one(ops, Grayscale) is not None
    out = torch.empty_like(y[:, :1] if mono else y)
    for k in range(N):
        s = k // frames
        img = y[k]
        f = pr["cj_factors"][s]
        for code in pr["cj_order"][s]:
            if code == _B:
                img = TF.adjust_brightness(img, float(f[0]))
            elif code == _C:
                img = TF.adjust_contrast(img, float(f[1]))
            elif code == _S:
                img = TF.adjust_saturation(img, float(f[2]))
            elif code == _H:
                img = TF.adjust_hue(img, float(f[3]))
        if pr["gray"][s]:
            img = TF.rgb_to_grayscale(img, num_output_channels=3)
        if pr["gamma"][s] != 1.0:
            img = TF.adjust_gamma(img, float(pr["gamma"][s]))
        if bl is not None and pr["blur_on"][s]:
            sg = float(pr["sigma"][s])
            img = TF.gaussian_blur(img, [bl.kernel_size, bl.kernel_size], [sg, sg])
        if bb is not None and pr["blur_on"][s]:
            img = _box_blur_reference(img, int(pr["ksize"][s]))
        if pr["solarize"][s] <= 1:
            img = TF.solarize(img, float(pr["solarize"][s]))
        if nz is not None and pr["noise_alpha"][s] > 0:
            a, key, P = (
                float(pr["noise_alpha"][s]),
                int(pr["noise_key"][s]),
                img.shape[1] * img.shape[2],
            )
            pix = torch.arange(P, device=img.device)
            fr = k % frames
            for c in range(3):
                idx = (fr * 3 + c) * P + pix
                if nz.dist is Dist.UNIFORM:
                    v = (1 - a) * img[c] + a * _uniform_noise_ref(key, idx).view(img.shape[1:])
                else:
                    v = img[c] + a * _noise_ref(key, idx).view(img.shape[1:])
                img[c] = v.clamp(0, 1)
        if mono:
            img = TF.rgb_to_grayscale(img, num_output_channels=1)
        if nm is not None:
            img = TF.normalize(img, list(nm.mean), list(nm.std))
            if nm.bgr:
                img = img.flip(0)
        if er is not None and pr["erase"][s][2] > 0:
            i, j, h, w = (int(v) for v in pr["erase"][s])
            if er.mode is EraseMode.PIXEL:
                fr = k % frames
                yy, xx = torch.meshgrid(
                    torch.arange(i, i + h, device=img.device),
                    torch.arange(j, j + w, device=img.device),
                    indexing="ij",
                )
                pix = yy * img.shape[2] + xx
                v = torch.stack(
                    [
                        _noise_ref(
                            int(pr["erase_key"][s]),
                            (fr * 3 + c) * img.shape[1] * img.shape[2] + pix,
                        )
                        for c in range(img.shape[0])
                    ]
                ).to(img.dtype)
            else:
                v = torch.tensor(pr["erase_value"][s], device=img.device, dtype=img.dtype)[
                    : img.shape[0], None, None
                ]
            img = TF.erase(img, i, j, h, w, v)
        out[k] = img
    if occlude:
        _occlude_reference(out, pr["occlude"], frames, _occlude_fill(ops))
    return out


# The Rust executor.

_EXECS: dict[tuple[tuple[AugOp, ...], str, int], _forebay.AugmentExec] = {}


def _exec(ops: Sequence[AugOp], dtype: DTypeArg | None, device: int) -> _forebay.AugmentExec | None:
    """Return the Rust executor of `ops`, or None when the extension has no CUDA.

    Cached per ops, output dtype and device.
    """
    from forebay import _forebay

    if not hasattr(_forebay, "AugmentExec"):
        return None
    from forebay._arrays import dtype_name

    dt = dtype_name(dtype)
    key = (tuple(ops), dt, int(device))

    def make() -> _forebay.AugmentExec:
        from forebay.geometric import _native_geo
        from forebay.kernels import ensure_compiled
        from forebay.randaugment import _native_ra

        ensure_compiled(device)
        gops = [o for o in ops if isinstance(o, _GEOMETRIC)]
        ra = _one(ops, RandAugment)
        return _forebay.AugmentExec(
            _native_geo(gops),
            _native_aug(ops),
            device=int(device),
            out_dtype=dt,
            ra=None if ra is None else _native_ra(ra),
        )

    return once(_EXECS, key, make)


_CPU_EXECS: dict[tuple[tuple[AugOp, ...], str], _forebay.CpuAugmentExec] = {}


def _cpu_exec(ops: Sequence[AugOp], dtype: DTypeArg | None) -> _forebay.CpuAugmentExec | None:
    """Return the CPU executor of `ops` (forebay_augment), or None when the extension has none.

    Cached per ops and output dtype.
    """
    from forebay import _forebay

    if not hasattr(_forebay, "CpuAugmentExec"):
        return None
    from forebay._arrays import dtype_name

    dt = dtype_name(dtype)
    key = (tuple(ops), dt)

    def make() -> _forebay.CpuAugmentExec:
        from forebay.geometric import _native_geo
        from forebay.randaugment import _native_ra

        gops = [o for o in ops if isinstance(o, _GEOMETRIC)]
        ra = _one(ops, RandAugment)
        return _forebay.CpuAugmentExec(
            _native_geo(gops),
            _native_aug(ops),
            out_dtype=dt,
            ra=None if ra is None else _native_ra(ra),
        )

    return once(_CPU_EXECS, key, make)


def fused(
    x: Array,
    ops: Sequence[AugOp],
    draw_keys: Sequence[int] | NDArray,
    frames: int = 1,
    dtype: DTypeArg | None = None,
    column: int = 0,
    occlude: bool = True,
    rows: int = 1,
) -> Array:
    """Augment a batch in one fused pass: the geometric resample, then the photometric ops.

    On CUDA, the work runs in Rust as one call to `forebay._forebay.AugmentExec`, which makes the
    draws, uploads them once and launches the Triton kernels. For host arrays, such as NumPy or CPU
    PyTorch, one call to `forebay._forebay.CpuAugmentExec` makes the same draws and does the
    kernels' arithmetic on the CPU. [`reference`][forebay.augment.reference], which applies
    torchvision op by op, is the reference to test against.

    Args:
        x: `uint8`, or `float32` in `[0, 1]`: `[N, 3, H, W]`, where `N = len(draw_keys) x frames`,
            or clips `[B, T, 3, H, W]`. Any DLPack array, on a CUDA device or in host memory.
            `RandAugment` takes `uint8` only.
        ops: The augmentation ops, in the order `Pipeline.transform` requires.
        draw_keys: Each sample's draw key (`batch["draw"]`).
        frames: The frames per sample. A clip's frames share its draws.
        dtype: The output dtype (`uint8`, `float32`, `bfloat16`, or `float16`). `None` means
            `float32`. `uint8` is refused when `Normalize` is present.
        column: As in [`params`][forebay.augment.params].
        occlude: Apply `Occlude`, if it is among the ops.
        rows: As in [`params`][forebay.augment.params].

    Returns:
        The augmented batch, `[N, 3, ch, cw]` or `[B, T, 3, ch, cw]` (one channel with `Grayscale`),
        as the same array type as `x`.
    """
    from forebay._arrays import cuda_device, dtype_name, host_input, is_host, wrap_like
    from forebay.host import stage_pool

    if dtype is not None and dtype_name(dtype) == "uint8" and _one(ops, Normalize) is not None:
        raise ValueError("augment: Normalize produces signed floats and cannot output uint8")
    pos = np.asarray(draw_keys, np.int64).reshape(-1)
    dev = cuda_device(x)
    ex = _exec(ops, dtype, dev) if dev is not None else None
    if ex is None and is_host(x):
        cx = _cpu_exec(ops, dtype)
        if cx is not None:
            return wrap_like(
                cx.run(
                    host_input(x),
                    int(frames),
                    pos,
                    int(column),
                    bool(occlude),
                    int(rows),
                    pool=stage_pool(),
                ),
                x,
            )
    if ex is None:
        # Clips: one draw per clip.
        if x.ndim == 5:
            B, T = x.shape[:2]
            y = reference(x.reshape(B * T, *x.shape[2:]), ops, draw_keys, T, column, occlude, rows)
            out = y.reshape(B, T, *y.shape[1:])
        else:
            out = reference(x, ops, draw_keys, frames, column, occlude, rows)
        if dtype is None:
            return out
        if dtype_name(dtype) == "uint8":
            return (out * 255.0).clamp(0.0, 255.0).round().to(torch.uint8)
        return out.to(dtype)
    return wrap_like(ex.run(x, int(frames), pos, int(column), bool(occlude), int(rows)), x)


class Augment:
    """The map stage that [`Pipeline.transform`][forebay.Pipeline.transform] adds.

    The `columns`, `[B, 3, H, W]` images or `[B, T, 3, H, W]` video, `uint8` or `float32` in
    `[0, 1]`, go through the fused kernels. The batch's other spatial targets go through
    `forebay.geometric` with the same geometric draws.

    Args:
        ops: The augmentation ops, in the order `Pipeline.transform` requires.
        columns: The image columns to augment.
        targets: `{column: role}` for the other spatial targets, as the sources and stages declare
            them. `None`: none.
        dtype: The output dtype of the augmented columns (`uint8`, `float32`, `bfloat16`, or
            `float16`). `None` means float32. `uint8` is refused when `Normalize` is present.
        salt: Mixed into the draw keys: the images' random group's (0: the samples' own draws).

    Raises:
        TypeError: An op is not an augmentation op.
        ValueError: The ops are out of order, an op kind appears twice, or an op's options are
            invalid. When the stage is called: none of `columns` is in the batch.
    """

    def __init__(
        self,
        ops: Sequence[AugOp],
        columns: Iterable[str],
        targets: Mapping[str, Role | str] | None = None,
        dtype: DTypeArg | None = None,
        salt: int = 0,
    ) -> None:
        _check(ops)
        if dtype is not None:
            from forebay._arrays import dtype_name

            if dtype_name(dtype) == "uint8" and _one(ops, Normalize) is not None:
                raise ValueError(
                    "augment: Normalize produces signed floats and cannot output uint8"
                )
        self.salt = salt
        self.ops, self.columns, self.dtype = tuple(ops), tuple(columns), dtype
        self.targets = targets
        # (what moves the targets: RandAugment's rotations, shears and translations do too)
        self._geo: tuple[GeometricOp, ...] = tuple(
            o
            for o in self.ops
            if isinstance(o, _GEOMETRIC)
            or (isinstance(o, RandAugment) and not GEOMETRIC.isdisjoint(o.ops))
        )
        # (one for the stage's life: it resolves the batch's spatial targets once)
        self._geometric = Geometric(self._geo, targets)

    def _runs_on(self, images: Mapping[str, str], lists: Set[str]) -> bool:
        """Whether a delivery thread can run the stage on `images`.

        `lists` are the batch's list columns, which the thread cannot move."""
        moved = _targets_of(self.targets or {}) if self._geo else {}
        return (
            bool(self.columns)
            and all(c in images for c in self.columns)
            and all(r is Role.NONE or c not in lists for c, r in moved.items())
        )

    def _native(
        self, columns: Mapping[str, tuple[int | None, str | None]], device: int
    ) -> _forebay.DeliveryStage:
        """The stage for a delivery thread; `columns` says where each batch column is."""
        from forebay import _forebay
        from forebay.geometric import _exec as geometric_exec, _role

        ex = _exec(self.ops, self.dtype, device)
        assert ex is not None
        oc = _one(self.ops, Occlude)
        images = [
            (columns[c], oc is not None and (oc.columns is None or c in oc.columns))
            for c in self.columns
        ]
        targets = _targets_of(self.targets or {}) if self._geo else {}
        moved = [
            (_role(r), columns[c])
            for c, r in targets.items()
            if c not in self.columns and r is not Role.NONE and c in columns
        ]
        if not moved:
            return _forebay.DeliveryStage.augment(ex, images, salt=self.salt)
        geo = geometric_exec(self._geo, device)
        assert geo is not None
        return _forebay.DeliveryStage.augment(ex, images, (geo, moved), salt=self.salt)

    def _others(self, batch: Batch) -> dict[str, Role]:
        if self.targets is None:
            return {}
        t = self._geometric._targets(batch)
        return {
            c: r
            for c, r in t.items()
            if c not in self.columns and r is not Role.NONE and c in batch
        }

    def __call__(self, batch: Batch) -> Batch:
        """Augment the batch's columns and transform its other spatial targets.

        Args:
            batch: Column name to array; needs `batch["draw"]` (or `batch["position"]`).

        Returns:
            A new batch with the augmented columns replaced.
        """
        return self._run(batch, 1)

    def _run(self, batch: Batch, rows: int) -> Batch:
        """The stage on a batch of which every `rows` rows in turn are one sample's."""
        out = dict(batch)
        cols = [c for c in self.columns if c in batch]
        pos = salted(batch_draws(batch), self.salt)
        lead = (
            cols
            and batch[cols[0]].ndim == 5
            and pos.size == batch[cols[0]].shape[0] * batch[cols[0]].shape[1]
        )
        # Image clips draw by their first frame's position.
        if lead:
            pos = pos.reshape(batch[cols[0]].shape[:2])[:, 0]
        if not cols:
            raise ValueError(f"augment: none of {self.columns} in the batch ({sorted(batch)})")
        oc = _one(self.ops, Occlude)
        for k, c in enumerate(cols):
            out[c] = fused(
                batch[c],
                self.ops,
                pos,
                1,
                self.dtype,
                column=k,
                occlude=oc is not None and (oc.columns is None or c in oc.columns),
                rows=rows,
            )
        others = self._others(batch) if self._geo else {}
        if others:
            from forebay.geometric import apply

            from forebay.geometric import _spatial

            tg = dict(others)
            size = _spatial(batch[cols[0]], Role.IMAGE)
            g = apply(dict(batch), self._geo, tg, pos, size=size)
            out.update({k: g[k] for k in others})
        return out
