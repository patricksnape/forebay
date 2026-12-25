"""The transforms that set the size of images.

They come first in a [`transform`][forebay.Pipeline.transform] chain.

All images of a batch must have the same size, so a chain starts with one of these unless the images
are stored at one size. They run inside the decoder, which reads only the part of the image that the
crop keeps, and at a reduced resolution where the format allows it. These chains are possible:

| chain | result |
|---|---|
| `RandomResizedCrop(s)` | a random crop, resized to `s`, as in torchvision |
| `Resize(n)`, `CenterCrop(s)` | the short side resized to `n`, then the centre |
| `Resize((h, w))` | the whole image, stretched |
| `Resize((h, w), fit=Fit.CONTAIN)` | the whole image, with black bars |
| `Resize((h, w), fit=Fit.COVER)` | scaled to cover `(h, w)`, then cropped at the centre |
| `CenterCrop(s)` | the centre of images that are stored at one size |
| `ResizeShortestEdge(sizes)` | the short side resized, padded to the largest image of the batch, as
in detectron2 |
| `ResizeShortestEdge(sizes)`, `Pad(multiple_of=n)` | the same, its sides multiples of `n` |

A [`CropBox`][forebay.CropBox] before `Resize((h, w))` crops to a box that the dataset records. A
`CenterCrop(s)` can also follow the stretched and `CONTAIN` forms. An `HFlip()` right after
`RandomResizedCrop`, `ResizeShortestEdge` or the `COVER` form also runs in the decoder.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import Any

from numpy.typing import ArrayLike

from forebay._checks import at_least, fields, positive_span
from forebay._typing import I64
from forebay.options import Crop, Fit, Interpolation, check_option
from forebay.units import Anywhere, Point


def _check_size(size: Any, where: str) -> None:
    """Check an output size: a whole number, or `(height, width)`.

    Raises:
        TypeError: `size` is neither.
        ValueError: A side is below 1."""
    if isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise ValueError(f"{where}: a size is one number or (height, width), not {size!r}")
        for v in size:
            at_least(v, 1, where)
    else:
        at_least(size, 1, where)


__all__ = [
    "CenterCrop",
    "CropBox",
    "Pad",
    "RandomResizedCrop",
    "Resize",
    "ResizeShortestEdge",
    "short_edge_sizes",
]


def _hw(size: int | Sequence[int], what: str) -> tuple[int, int]:
    if isinstance(size, int):
        return (size, size)
    s = tuple(int(x) for x in size)
    if len(s) != 2 or min(s) < 1:
        raise ValueError(f"{what}: size is a positive int or (height, width), got {size!r}")
    return (s[0], s[1])


@dataclass(frozen=True)
class Resize:
    """Resize images or video frames.

    ```python
    forebay.Resize(256)  # the short side to 256; add a CenterCrop
    forebay.Resize((224, 224))  # stretched to 224 x 224
    forebay.Resize((640, 640), fit=forebay.Fit.CONTAIN)  # letterboxed
    ```

    Args:
        size: One number resizes the short side to it and keeps the aspect ratio, as in torchvision.
            Follow it with `CenterCrop`, because the images still differ in shape. `(height, width)`
            gives exactly that size. `None` uses the shape of each batch's bucket, with
            `Buckets(sizes=)` or `RandomSize`.
        fit: How to fit an image to `(height, width)`. `Fit.SQUASH` stretches it, `CONTAIN` pads it,
            and `COVER` crops it.
        interpolation: The resampling filter.
        fill: The padding colour for video, as a grey level or `(r, g, b)` from 0 to 255. It also
            fills the parts of a crop box that lie outside the frame. By default, padding is black,
            and crop boxes repeat the frame's edge. Images are always padded with black.

    Raises:
        TypeError: `size` is not a whole number or a pair of them.
        ValueError: `size` is below 1, or `fill` is not a colour."""

    size: int | tuple[int, int] | None
    _: KW_ONLY
    fit: Fit = Fit.SQUASH
    interpolation: Interpolation = Interpolation.BILINEAR
    fill: int | tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.size is not None:
            _check_size(self.size, "forebay.Resize(size=)")
        Fit.of(self.fit, "forebay.Resize(fit=)")
        Interpolation.of(self.interpolation, "forebay.Resize(interpolation=)")
        if self.fill is not None:
            v = (self.fill,) * 3 if isinstance(self.fill, (int, float)) else tuple(self.fill)
            if len(v) != 3 or not all(0 <= x <= 255 for x in v):
                raise ValueError(
                    f"forebay.Resize(fill=): a grey level 0-255 or (r, g, b), got {self.fill!r}"
                )


@dataclass(frozen=True)
class CenterCrop:
    """Keep the centre of each image.

    Where the crop is larger than the image, its borders are black, as with torchvision's
    `CenterCrop`.

    Args:
        size: The crop's size: an int for a square, or `(height, width)`.

    Raises:
        TypeError: `size` is not a whole number or a pair of them.
        ValueError: `size` is below 1.
    """

    size: int | tuple[int, int]

    def __post_init__(self) -> None:
        _check_size(self.size, "forebay.CenterCrop(size=)")


@dataclass(frozen=True)
class RandomResizedCrop:
    """Crop a random area and aspect ratio of each image and resize it to `size`.

    It works as torchvision's `RandomResizedCrop` does.

    Args:
        size: The output size: an int for a square, or `(height, width)`. `None` with
            `Buckets(sizes=)` or `RandomSize`: each batch's shape.
        scale: The range of the crop's area, as a fraction of the image's. With `ratio=None`, a
            fraction of the largest box of the output's shape that fits the image.
        ratio: The range of the crop's aspect ratio (width / height). `None`: the output's, so that
            nothing is stretched.
        at: Where the crop is: [`Anywhere`][forebay.Anywhere] inside the image, or centred on a
            [`Point`][forebay.Point].
        interpolation: The resampling filter.

    Raises:
        TypeError: `size` is not a whole number or a pair of them.
        ValueError: `size` is below 1, `scale` or `ratio` is not positive, or is reversed, or
            `scale` is above 1 with `ratio=None`.
    """

    size: int | tuple[int, int] | None
    _: KW_ONLY
    scale: tuple[float, float] = (0.08, 1.0)
    ratio: tuple[float, float] | None = (3 / 4, 4 / 3)
    at: Anywhere | Point = Anywhere()
    interpolation: Interpolation = Interpolation.BILINEAR

    def __post_init__(self) -> None:
        if self.size is not None:
            _check_size(self.size, "forebay.RandomResizedCrop(size=)")
        Interpolation.of(self.interpolation, "forebay.RandomResizedCrop(interpolation=)")
        fields(positive_span, self, "scale" if self.ratio is None else "scale ratio", "forebay.")
        check_option(self.at, (Anywhere, Point), "forebay.RandomResizedCrop(at=)")
        if self.ratio is None and self.scale[1] > 1:
            raise ValueError(
                f"forebay.RandomResizedCrop(scale={self.scale}, ratio=None): at most 1, the "
                "largest box of the output's shape that fits the image"
            )


@dataclass(frozen=True)
class ResizeShortestEdge:
    """Resize each image's short side to a length drawn from `sizes`.

    It works as detectron2's `ResizeShortestEdge` does.

    The long side is capped at `max_size`, and the batch is padded with black on the right and
    bottom to one canvas. A [`Pad`][forebay.Pad] after it rounds the canvas up. With a
    [`StorageWindow`][forebay.StorageWindow], the canvas fits the batch's largest image; otherwise
    it fits the largest image possible. Each image's resized `(height, width)` is in
    `batch["image_size"]`. It needs the dataset's `width` and `height` attributes.

    Args:
        sizes: One to sixteen short-side lengths, in pixels; each image draws one.
        max_size: The longest the long side may be, in pixels.
        interpolation: The resampling filter.

    Raises:
        TypeError: A length is not a whole number.
        ValueError: A length is below 1.
    """

    sizes: int | tuple[int, ...]
    _: KW_ONLY
    max_size: int = 1333
    interpolation: Interpolation = Interpolation.BILINEAR

    def __post_init__(self) -> None:
        for v in self.sizes if isinstance(self.sizes, (tuple, list)) else (self.sizes,):
            at_least(v, 1, "forebay.ResizeShortestEdge(sizes=)")
        Interpolation.of(self.interpolation, "forebay.ResizeShortestEdge(interpolation=)")


@dataclass(frozen=True)
class Pad:
    """Round a batch's canvas up to a multiple of a number, after `ResizeShortestEdge`.

    Backbones that halve their input several times need sides divisible by 32, for example. The
    padding is black, on the right and the bottom, and flips move each image inside it.

    ```python
    # detectron2's training sizes.
    forebay.ResizeShortestEdge((640, 672, 704, 736, 768, 800), max_size=1333),
    forebay.Pad(multiple_of=32)
    ```

    Args:
        multiple_of: The canvas's height and width are rounded up to multiples of this.

    Raises:
        TypeError: `multiple_of` is not a whole number.
        ValueError: `multiple_of` is below 1.
    """

    _: KW_ONLY
    multiple_of: int

    def __post_init__(self) -> None:
        at_least(self.multiple_of, 1, "forebay.Pad(multiple_of=)")


@dataclass(frozen=True)
class CropBox:
    """Crop each image or clip to a box that the dataset or an annotation set records.

    It comes first in a chain, before the `Resize((height, width))` that gives the output's size.
    The image decoders read only the box:

    ```python
    # One sample per annotated face, its box scaled by up to 20% and moved by up to 10%.
    plan = forebay.Plan(ds, global_batch_size=32, units=forebay.Rows(within="faces"))
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(
        forebay.CropBox("box", jitter=(0.2, 0.1)), forebay.Resize((224, 224))
    )
    ```

    Where a box reaches past the image, the image's edge is repeated. A clip keeps one box for all
    its frames.

    Args:
        box: The box's name: the four numeric columns `<box>_x0`, `<box>_y0`, `<box>_x1` and
            `<box>_y1`, in source pixels. They belong to the annotation set that the plan's units
            name with `within=`, or else to the dataset.
        jitter: `(scale, shift)`: the largest relative change of the box's size and of its centre,
            drawn per sample.

    Raises:
        ValueError: `jitter` is not two numbers of at least 0."""

    box: str
    _: KW_ONLY
    jitter: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if len(tuple(self.jitter)) != 2 or min(self.jitter) < 0:
            raise ValueError(f"CropBox(jitter={self.jitter}): (scale, shift) of at least 0")
        object.__setattr__(self, "jitter", (float(self.jitter[0]), float(self.jitter[1])))


SIZING = (Resize, CenterCrop, RandomResizedCrop, ResizeShortestEdge, Pad)


@dataclass(frozen=True)
class Fused:
    """A chain's opening run, as the image decoder's crop settings (`Image`'s internal spec fields).

    `size` None: the images' stored size, or each batch's bucket shape. `crop_resize` None with
    `stored_crop`: a centre crop of images stored at one size."""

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
    #: The columns the crops are centred on.
    at: Point | None = None
    ops: tuple[object, ...] = field(default=())


_FLIPS_IN_DECODER = (Crop.RANDOM_RESIZED, Crop.RANDOM_SHAPED, Crop.SHORT_EDGE, Crop.COVER)


def fuse(ops: Sequence[object]) -> tuple[Fused | None, tuple[object, ...]]:
    """Split a transform chain into the image decoder's opening run and the rest.

    Returns:
        `(fused, rest)`: the decoder's settings (None when the chain does not size the images) and
        the transforms that run on the decoded batch.

    Raises:
        ValueError: A sizing transform is not part of the opening run, or the opening run is not one
            the decoder runs (see this module's table)."""
    from forebay.geometric import HFlip

    ops = tuple(ops)
    if any(isinstance(o, CropBox) for o in ops):
        raise ValueError("transform: a CropBox opens the chain, before any other transform")
    n = 0
    while n < len(ops) and isinstance(ops[n], SIZING):
        n += 1
    late = [type(o).__name__ for o in ops[n:] if isinstance(o, SIZING)]
    if late:
        raise ValueError(
            f"transform: {', '.join(late)} after {type(ops[n]).__name__}: the sizing transforms "
            f"(Resize, CenterCrop, RandomResizedCrop, ResizeShortestEdge, Pad) open the chain, "
            f"before any other transform"
        )
    head, rest = ops[:n], ops[n:]
    if not head:
        return None, rest
    f = _decoder_run(head)
    if rest and isinstance(rest[0], HFlip) and f.crop in _FLIPS_IN_DECODER:
        flip = rest[0]
        # The decoder flips half of the images, keypoints unswapped.
        if flip.p == 0.5 and not flip.pairs:
            f = replace(f, flip=True, ops=head + (flip,))
            rest = rest[1:]
    return f, rest


def _decoder_run(head: tuple[object, ...]) -> Fused:
    """The decoder settings for an opening run of sizing transforms (see the module's table)."""
    names = ", ".join(type(o).__name__ for o in head)
    a = head[0]
    b = head[1] if len(head) > 1 else None
    if len(head) > 2:
        raise ValueError(f"transform: {names}: at most a resize and a crop or pad open the chain")
    if isinstance(a, RandomResizedCrop) and b is None:
        low, high = a.ratio or (1.0, 1.0)
        return Fused(
            Crop.RANDOM_SHAPED if a.ratio is None else Crop.RANDOM_RESIZED,
            None if a.size is None else _hw(a.size, "RandomResizedCrop"),
            scale=(float(a.scale[0]), float(a.scale[1])),
            ratio=(float(low), float(high)),
            at=a.at if isinstance(a.at, Point) else None,
            interpolation=a.interpolation,
            ops=head,
        )
    if isinstance(a, ResizeShortestEdge) and (b is None or isinstance(b, Pad)):
        step = 1 if b is None else int(b.multiple_of)
        sizes = (a.sizes,) if isinstance(a.sizes, int) else tuple(int(x) for x in a.sizes)
        if not sizes or len(sizes) > 16:
            raise ValueError("ResizeShortestEdge: 1-16 short-side lengths")
        m = -(-int(a.max_size) // step) * step
        return Fused(
            Crop.SHORT_EDGE,
            (m, m),
            crop_resize=sizes + (int(a.max_size), step),
            interpolation=a.interpolation,
            ops=head,
        )
    if isinstance(a, CenterCrop) and b is None:
        return Fused(Crop.CENTER, _hw(a.size, "CenterCrop"), stored_crop=True, ops=head)
    if isinstance(a, Resize) and isinstance(b, CenterCrop):
        out = _hw(b.size, "CenterCrop")
        if isinstance(a.size, int):
            if a.fit is not Fit.SQUASH:
                raise ValueError(
                    f"transform: {names}: Resize(int) keeps the aspect ratio already; fit= is for "
                    f"a (height, width) size"
                )
            return Fused(
                Crop.CENTER,
                out,
                crop_resize=(int(a.size),),
                interpolation=a.interpolation,
                ops=head,
            )
        if a.size is None:
            raise ValueError(f"transform: {names}: Resize(None) is for Buckets(sizes=)")
        rs = _hw(a.size, "Resize")
        if a.fit is Fit.COVER:
            raise ValueError(f"transform: {names}: Resize(fit=Fit.COVER) already crops to its size")
        return Fused(
            Crop.CENTER,
            out,
            crop_resize=rs,
            letterbox=a.fit is Fit.CONTAIN,
            interpolation=a.interpolation,
            ops=head,
        )
    if isinstance(a, Resize) and b is None:
        if isinstance(a.size, int):
            raise ValueError(
                f"transform: Resize({a.size}) keeps each image's aspect ratio, so the images "
                f"differ in shape and do not batch: follow it with CenterCrop, or give Resize a "
                f"(height, width)"
            )
        size = None if a.size is None else _hw(a.size, "Resize")
        if a.fit is Fit.COVER:
            return Fused(Crop.COVER, size, interpolation=a.interpolation, ops=head)
        fill: tuple[int, int, int] | None = None
        if isinstance(a.fill, (int, float)):
            fill = (int(a.fill), int(a.fill), int(a.fill))
        elif a.fill is not None:
            fill = (int(a.fill[0]), int(a.fill[1]), int(a.fill[2]))
        return Fused(
            Crop.NONE,
            size,
            letterbox=a.fit is Fit.CONTAIN,
            interpolation=a.interpolation,
            fill=fill,
            ops=head,
        )
    raise ValueError(
        f"transform: {names}: not a chain the image decoder runs; the sizing transforms open the "
        f"chain as one of: RandomResizedCrop; Resize, CenterCrop; Resize; CenterCrop; "
        f"ResizeShortestEdge, with a Pad after it or without"
    )


def short_edge_sizes(
    seed: int,
    draw_keys: ArrayLike,
    widths: Iterable[float],
    heights: Iterable[float],
    choices: Sequence[int],
    max_size: int,
) -> I64:
    """Compute the resized `(h, w)` of each item for `forebay.ResizeShortestEdge`.

    The engine's first draw for the item (splitmix64 keyed by the seed and the draw key) picks the
    short side from `choices`, then detectron2's `get_output_shape` gives the size.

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
