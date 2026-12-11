"""The transforms that size images: `Resize`, `CenterCrop`, `RandomResizedCrop` and `ResizeShortestEdge`.

They open a [`Pipeline.transform`][forebay.Pipeline.transform] chain. Forebay runs them, with an `HFlip` that follows
them, inside the image decoder: the decoder reads only the part of the image the crop keeps (a JPEG can be decoded at
a reduced scale) and resamples it straight to the output size, so no full-size image is ever written out. The rest of
the chain runs on the decoded batch.

Every image in a batch must end up the same size, so a chain over an image column starts with a sizing transform that
fixes it, unless the images are all stored at one size. The chains the decoder runs:

| chain | result |
|---|---|
| `RandomResizedCrop(s)` | torchvision's `RandomResizedCrop(s)` |
| `Resize(n)`, `CenterCrop(s)` | the short side resized to `n`, then the centre `s` (torchvision's ImageNet evaluation) |
| `Resize((h, w))`, `CenterCrop(s)` | the image stretched to `(h, w)`, then the centre `s` |
| `Resize((h, w), fit=Fit.CONTAIN)`, `CenterCrop(s)` | fitted inside `(h, w)` with black bars, then the centre `s` |
| `Resize((h, w))` | the whole image stretched to `(h, w)` |
| `Resize((h, w), fit=Fit.CONTAIN)` | the whole image fitted inside `(h, w)` with black bars (letterbox) |
| `Resize((h, w), fit=Fit.COVER)` | scaled to cover `(h, w)`, the overflow cropped at the centre (kohya's buckets) |
| `CenterCrop(s)` | the centre `s` of images stored at one size |
| `ResizeShortestEdge(sizes)` | detectron2's `ResizeShortestEdge`, padded to a canvas per batch |

An `HFlip()` right after `RandomResizedCrop`, `ResizeShortestEdge` or a `fit=Fit.COVER` resize flips in the decoder
too; elsewhere it runs on the batch.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace

from numpy.typing import ArrayLike

from forebay._typing import I64
from forebay.options import Crop, Fit, Interpolation

__all__ = ["CenterCrop", "RandomResizedCrop", "Resize", "ResizeShortestEdge", "short_edge_sizes"]


def _hw(size: int | Sequence[int], what: str) -> tuple[int, int]:
    if isinstance(size, int):
        return (size, size)
    s = tuple(int(x) for x in size)
    if len(s) != 2 or min(s) < 1:
        raise ValueError(f"{what}: size is a positive int or (height, width), got {size!r}")
    return (s[0], s[1])


@dataclass(frozen=True)
class Resize:
    """Resize each image.

    Args:
        size: An int resizes the short side to it and keeps the aspect ratio, as torchvision's `Resize(n)`; follow
            it with `CenterCrop`, since the images still differ in shape. `(height, width)` gives exactly that size,
            fitted as `fit` says. `None` with `Pipeline.image(buckets=)`: each batch's bucket shape.
        fit: For a `(height, width)` size: `Fit.SQUASH` stretches the image to it, `Fit.CONTAIN` keeps the aspect
            ratio and fills the rest (letterbox), `Fit.COVER` keeps the aspect ratio and crops the overflow at the
            centre.
        interpolation: The resampling filter.
        fill: Video: the padding colour, a grey level or `(r, g, b)` from 0 to 255, for `Fit.CONTAIN` and for
            crop boxes that reach past the frame (`None`: black bars, and the frame's edge pixels repeated). Images
            letterbox in black.
    """

    size: int | tuple[int, int] | None
    fit: Fit = Fit.SQUASH
    interpolation: Interpolation = Interpolation.BILINEAR
    fill: int | tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        Fit.of(self.fit, "forebay.Resize(fit=)")
        Interpolation.of(self.interpolation, "forebay.Resize(interpolation=)")
        if self.fill is not None:
            v = (self.fill,) * 3 if isinstance(self.fill, (int, float)) else tuple(self.fill)
            if len(v) != 3 or not all(0 <= x <= 255 for x in v):
                raise ValueError(f"forebay.Resize(fill=): a grey level 0-255 or (r, g, b), got {self.fill!r}")


@dataclass(frozen=True)
class CenterCrop:
    """Keep the centre of each image.

    Args:
        size: The crop's size: an int for a square, or `(height, width)`.
    """

    size: int | tuple[int, int]


@dataclass(frozen=True)
class RandomResizedCrop:
    """Crop a random area and aspect ratio of each image and resize it to `size`, as torchvision's `RandomResizedCrop`.

    Args:
        size: The output size: an int for a square, or `(height, width)`. `None` with `Pipeline.image(buckets=)`: each
            batch's bucket shape.
        scale: The range of the crop's area, as a fraction of the image's.
        ratio: The range of the crop's aspect ratio (width / height).
        interpolation: The resampling filter.
    """

    size: int | tuple[int, int] | None
    scale: tuple[float, float] = (0.08, 1.0)
    ratio: tuple[float, float] = (3 / 4, 4 / 3)
    interpolation: Interpolation = Interpolation.BILINEAR

    def __post_init__(self) -> None:
        Interpolation.of(self.interpolation, "forebay.RandomResizedCrop(interpolation=)")


@dataclass(frozen=True)
class ResizeShortestEdge:
    """Resize each image's short side to a length drawn from `sizes`, as detectron2's `ResizeShortestEdge`.

    The long side is capped at `max_size`, and the batch is padded on the right and bottom to a canvas whose sides are
    multiples of `divisibility`. Each image's resized `(height, width)` is in `batch["image_size"]`. It needs the
    dataset's `width` and `height` attributes.

    Args:
        sizes: One to sixteen short-side lengths, in pixels; each image draws one.
        max_size: The longest the long side may be, in pixels.
        divisibility: The canvas's sides are rounded up to multiples of this.
        interpolation: The resampling filter.
    """

    sizes: int | tuple[int, ...]
    max_size: int = 1333
    divisibility: int = 32
    interpolation: Interpolation = Interpolation.BILINEAR

    def __post_init__(self) -> None:
        Interpolation.of(self.interpolation, "forebay.ResizeShortestEdge(interpolation=)")


SIZING = (Resize, CenterCrop, RandomResizedCrop, ResizeShortestEdge)


@dataclass(frozen=True)
class Fused:
    """A chain's opening run, as the image decoder's crop settings (`Pipeline.image`'s internal spec fields).

    `size` None: the images' stored size, or each batch's bucket shape. `crop_resize` None with `stored_crop`: a
    centre crop of images stored at one size."""

    crop: Crop
    size: tuple[int, int] | None
    crop_resize: tuple[int, ...] | None = None
    letterbox: bool = False
    scale: tuple[float, float] = (0.08, 1.0)
    ratio: tuple[float, float] = (3 / 4, 4 / 3)
    flip: bool = False
    interpolation: Interpolation = Interpolation.BILINEAR
    stored_crop: bool = False
    #: Resize(fill=): the padding colour (video).
    fill: tuple[int, int, int] | None = None
    ops: tuple[object, ...] = field(default=())


_FLIPS_IN_DECODER = (Crop.RANDOM_RESIZED, Crop.SHORT_EDGE, Crop.COVER)


def fuse(ops: Sequence[object]) -> tuple[Fused | None, tuple[object, ...]]:
    """Split a transform chain into the image decoder's opening run and the rest.

    Returns:
        `(fused, rest)`: the decoder's settings (None when the chain does not size the images) and the transforms
        that run on the decoded batch.

    Raises:
        ValueError: A sizing transform is not part of the opening run, or the opening run is not one the decoder
            runs (see this module's table)."""
    from forebay.geometric import HFlip

    ops = tuple(ops)
    n = 0
    while n < len(ops) and isinstance(ops[n], SIZING):
        n += 1
    late = [type(o).__name__ for o in ops[n:] if isinstance(o, SIZING)]
    if late:
        raise ValueError(f"transform: {', '.join(late)} after {type(ops[n]).__name__}: the sizing transforms "
                         f"(Resize, CenterCrop, RandomResizedCrop, ResizeShortestEdge) open the chain, before any "
                         f"other transform")
    head, rest = ops[:n], ops[n:]
    if not head:
        return None, rest
    f = _decoder_run(head)
    if rest and isinstance(rest[0], HFlip) and f.crop in _FLIPS_IN_DECODER:
        flip = rest[0]
        if flip.p == 0.5 and not flip.pairs:  # (the decoder flips half of the images, keypoints unswapped)
            f = replace(f, flip=True, ops=head + (flip,))
            rest = rest[1:]
    return f, rest


def _decoder_run(head: tuple[object, ...]) -> Fused:
    """The decoder settings for an opening run of sizing transforms (see the module's table)."""
    names = ", ".join(type(o).__name__ for o in head)
    a = head[0]
    b = head[1] if len(head) > 1 else None
    if len(head) > 2:
        raise ValueError(f"transform: {names}: at most a resize and a centre crop open the chain")
    if isinstance(a, RandomResizedCrop) and b is None:
        return Fused(Crop.RANDOM_RESIZED, None if a.size is None else _hw(a.size, "RandomResizedCrop"),
                     scale=(float(a.scale[0]), float(a.scale[1])), ratio=(float(a.ratio[0]), float(a.ratio[1])),
                     interpolation=a.interpolation, ops=head)
    if isinstance(a, ResizeShortestEdge) and b is None:
        sizes = (a.sizes,) if isinstance(a.sizes, int) else tuple(int(x) for x in a.sizes)
        if not sizes or len(sizes) > 16:
            raise ValueError("ResizeShortestEdge: 1-16 short-side lengths")
        m = -(-int(a.max_size) // int(a.divisibility)) * int(a.divisibility)
        return Fused(Crop.SHORT_EDGE, (m, m), crop_resize=sizes + (int(a.max_size), int(a.divisibility)),
                     interpolation=a.interpolation, ops=head)
    if isinstance(a, CenterCrop) and b is None:
        return Fused(Crop.CENTER, _hw(a.size, "CenterCrop"), stored_crop=True, ops=head)
    if isinstance(a, Resize) and isinstance(b, CenterCrop):
        out = _hw(b.size, "CenterCrop")
        if isinstance(a.size, int):
            if a.fit is not Fit.SQUASH:
                raise ValueError(f"transform: {names}: Resize(int) keeps the aspect ratio already; fit= is for a "
                                 f"(height, width) size")
            return Fused(Crop.CENTER, out, crop_resize=(int(a.size),), interpolation=a.interpolation, ops=head)
        if a.size is None:
            raise ValueError(f"transform: {names}: Resize(None) is for Pipeline.image(buckets=)")
        rs = _hw(a.size, "Resize")
        if a.fit is Fit.COVER:
            raise ValueError(f"transform: {names}: Resize(fit=Fit.COVER) already crops to its size")
        return Fused(Crop.CENTER, out, crop_resize=rs, letterbox=a.fit is Fit.CONTAIN, interpolation=a.interpolation,
                     ops=head)
    if isinstance(a, Resize) and b is None:
        if isinstance(a.size, int):
            raise ValueError(f"transform: Resize({a.size}) keeps each image's aspect ratio, so the images differ in "
                             f"shape and do not batch: follow it with CenterCrop, or give Resize a (height, width)")
        size = None if a.size is None else _hw(a.size, "Resize")
        if a.fit is Fit.COVER:
            return Fused(Crop.COVER, size, interpolation=a.interpolation, ops=head)
        fill: tuple[int, int, int] | None = None
        if isinstance(a.fill, (int, float)):
            fill = (int(a.fill), int(a.fill), int(a.fill))
        elif a.fill is not None:
            fill = (int(a.fill[0]), int(a.fill[1]), int(a.fill[2]))
        return Fused(Crop.NONE, size, letterbox=a.fit is Fit.CONTAIN, interpolation=a.interpolation, fill=fill,
                     ops=head)
    raise ValueError(f"transform: {names}: not a chain the image decoder runs; the sizing transforms open the chain "
                     f"as one of: RandomResizedCrop; Resize, CenterCrop; Resize; CenterCrop; ResizeShortestEdge")


def short_edge_sizes(seed: int, draw_keys: ArrayLike, widths: Iterable[float], heights: Iterable[float],
                     choices: Sequence[int], max_size: int) -> I64:
    """Compute the resized `(h, w)` of each item for `forebay.ResizeShortestEdge`.

    The lane's first draw for the item (splitmix64 keyed by the seed and the draw key) picks the short side from
    `choices`, then detectron2's `get_output_shape` gives the size.

    Args:
        seed: The plan seed.
        draw_keys: Each item's draw key (`batch["draw"]`).
        widths: Each item's source width.
        heights: Each item's source height.
        choices: The short side lengths drawn from (`ResizeShortestEdge(sizes=)`).
        max_size: Cap of the long side (`ResizeShortestEdge(max_size=)`).

    Returns:
        `int64 [N, 2]`: `(h, w)` per item."""
    import numpy as np

    M = 0xFFFFFFFFFFFFFFFF
    out = []
    for p, w, h in zip(np.asarray(draw_keys, np.uint64).tolist(), widths, heights):
        st = (int(seed) ^ (int(p) * 0xD1B54A32D192ED03)) & M
        st = (st + 0x9E3779B97F4A7C15) & M
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
        u = ((z ^ (z >> 31)) >> 11) / float(1 << 53)
        size = float(choices[min(int(u * len(choices)), len(choices) - 1)])
        w, h = float(w), float(h)
        scale = size / min(w, h)
        nh, nw = (size, scale * w) if h < w else (scale * h, size)
        if max(nh, nw) > max_size:
            k = max_size / max(nh, nw)
            nh, nw = nh * k, nw * k
        out.append((int(nh + 0.5), int(nw + 0.5)))
    return np.asarray(out, np.int64).reshape(-1, 2)
