"""Image clips: video frames stored as image rows in order, read as T-frame clips.

`forebay._bind` compiles `Clips(group=)` into them:

```python
units = ClipUnits(
    first=[0, 120], rows=[120, 80], box=[(10, 20, 110, 140), (0, 0, 64, 64)]
)
FrameClips(8, units, jitter=(0.1, 0.05))
```

The plan's items are then units; each becomes `frames` consecutive rows at a random start, cropped
around the unit's box (only the box is decoded). `window_stride` instead splits every unit into
fixed T-row windows; `extra` delivers another blob column (e.g. optical flow) per clip.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import SupportsFloat, SupportsInt, TypeAlias

from forebay.options import Codec, DType, DTypeArg, dtype_of


#: One unit's crop box: x0, y0, x1, y1 in source pixels.
Box: TypeAlias = tuple[float, float, float, float]
_NO_BOX: Box = (0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True, init=False)
class ClipUnits:
    """The units image clips are cut from, given as columns.

    Like [`forebay._UnitTable`][forebay._UnitTable] for video.

    Each unit has its first row, its number of rows, its crop box, and optionally the row whose
    `extra` column the clip delivers. The columns may be sequences or NumPy arrays; they are stored
    as tuples.

    Args:
        first: Each unit's first image row.
        rows: Each unit's number of rows, at least 1.
        box: Each unit's crop box, `(x0, y0, x1, y1)` in source pixels. `None`: whole images, whose
            sizes the dataset does not record.
        extra_row: Each unit's row whose `extra` column the clip delivers. `None` uses each clip's
            first row.
        window_of: For each unit, the unit it is a window of, as set by `Clips.windowed()`. `None`
            when the units are not windowed.

    Raises:
        ValueError: The columns have different lengths, a box does not have 4 numbers, or a unit has
            no rows.
    """

    first: tuple[int, ...]
    rows: tuple[int, ...]
    box: tuple[Box, ...] | None
    extra_row: tuple[int, ...] | None
    window_of: tuple[int, ...] | None = field(repr=False)

    def __init__(
        self,
        first: Iterable[SupportsInt],
        rows: Iterable[SupportsInt],
        box: Iterable[Iterable[SupportsFloat]] | None,
        extra_row: Iterable[SupportsInt] | None = None,
        window_of: Iterable[SupportsInt] | None = None,
    ) -> None:
        s = object.__setattr__
        s(self, "first", tuple(int(v) for v in first))
        s(self, "rows", tuple(int(v) for v in rows))
        boxes = None if box is None else tuple(tuple(float(c) for c in b) for b in box)
        if boxes is not None and any(len(b) != 4 for b in boxes):
            raise ValueError("ClipUnits.box: (x0, y0, x1, y1) per unit")
        s(self, "box", boxes)
        n = len(self.first)
        held = n if self.box is None else len(self.box)
        if len(self.rows) != n or held != n:
            raise ValueError(
                f"ClipUnits: first, rows and box differ in length ({n}, {len(self.rows)}, {held})"
            )
        if any(r < 1 for r in self.rows):
            raise ValueError("ClipUnits.rows: at least 1 row per unit")
        for name, v in (("extra_row", extra_row), ("window_of", window_of)):
            t = None if v is None else tuple(int(x) for x in v)
            if t is not None and len(t) != n:
                raise ValueError(f"ClipUnits.{name}: one per unit")
            s(self, name, t)

    def __len__(self) -> int:
        return len(self.first)


@dataclass(frozen=True, init=False)
class ClipExtra:
    """Another blob column delivered with each clip, as `batch[blob]` `[B, *shape]` of `dtype`.

    For example optical flow with `frames=2`.

    Args:
        blob: Name of the blob column.
        dtype: Element dtype of the decoded blob.
        shape: Shape of one clip's decoded blob (without the batch dim).
        codec: [`forebay.Codec`][forebay.Codec] the blob is stored with: `RAW`, `SHUFFLE_ZSTD` or
            `FBZC` (`forebay.writer.encode_blob`).

    Raises:
        TypeError: `dtype` or `codec` is a string / not a supported member.
    """

    blob: str
    dtype: DType
    shape: tuple[int, ...]
    codec: Codec = Codec.RAW

    def __init__(
        self, blob: str, dtype: DTypeArg, shape: Iterable[SupportsInt], codec: Codec = Codec.RAW
    ) -> None:
        object.__setattr__(self, "blob", blob)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "codec", codec)
        self.__post_init__()

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", dtype_of(self.dtype, "ClipExtra(dtype=)"))
        object.__setattr__(self, "shape", tuple(int(v) for v in self.shape))
        Codec.of_any(self.codec, "ClipExtra(codec=)", (Codec.RAW, Codec.SHUFFLE_ZSTD, Codec.FBZC))

    def _wire(self) -> tuple[str, int, str, int]:
        """(blob, decoded bytes, codec, element bytes) for the image engine."""
        import numpy as np

        el = np.dtype(self.dtype.value).itemsize
        return (self.blob, math.prod(self.shape) * el, self.codec.value, el)


@dataclass(frozen=True)
class FrameClips:
    """Read clips of consecutive image rows, `frames` rows per clip from `units` (`.image(clips=)`).

    `batch["image"]` is `uint8 [B, T, 3, H, W]`. `batch["row"]` is `[B, T]`, `batch["crop"]` is
    `[B, T, 4]` and `batch["unit"]` is `[B]`.

    Args:
        frames: The frames `T` per clip, at least 1.
        units: The [`ClipUnits`][ClipUnits] the clips are cut from.
        jitter: `(size, shift)`: how much the crop box is jittered, as fractions of the box, as in
            `.video(crop_jitter=)`.
        window_stride: Split every unit into windows of `T` rows, starting every `window_stride`
            rows; with `window_stride=frames`, the windows are back to back. A remainder of at least
            `T / 2` rows gets a last window that ends at the unit's end, and a unit shorter than `T`
            is one window. Each window becomes a unit with a fixed start, so a long unit contributes
            `len / stride` clips per epoch, and a window plan reads only the frames its clips show;
            overlapping windows share their rows' bytes. `None` takes one clip per unit at a random
            start.
        extra: A [`forebay.ClipExtra`][forebay.ClipExtra] column delivered with each clip, read from
            the unit's `extra_row`, or else from the clip's first row.

    Raises:
        TypeError: `units` is not a `ClipUnits`, or `extra` is not a `ClipExtra`.
        ValueError: `frames` or `window_stride` is below 1, or `jitter` is not a pair.
    """

    frames: int
    units: ClipUnits
    jitter: tuple[float, float] = (0.0, 0.0)
    window_stride: int | None = None
    extra: ClipExtra | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.units, ClipUnits):
            raise TypeError(f"Clips(units=): expected ClipUnits (got {type(self.units).__name__})")
        if self.extra is not None and not isinstance(self.extra, ClipExtra):
            raise TypeError(
                "Clips(extra=): expected forebay.ClipExtra or None "
                f"(got {type(self.extra).__name__})"
            )
        if int(self.frames) < 1:
            raise ValueError("Clips(frames=): at least 1")
        object.__setattr__(self, "frames", int(self.frames))
        j = tuple(float(v) for v in self.jitter)
        if len(j) != 2:
            raise ValueError("Clips(jitter=): (size, shift)")
        object.__setattr__(self, "jitter", j)
        if self.window_stride is not None and int(self.window_stride) < 1:
            raise ValueError("Clips(window_stride=): at least 1 row")

    def windowed(self) -> FrameClips:
        """Return these clips with each unit split into its windows.

        With `window_stride` `None` the clips are returned unchanged.

        Returns:
            Clips with `window_stride` `None` and `units.window_of` set.
        """
        if self.window_stride is None:
            return self
        t, stride, u = self.frames, int(self.window_stride), self.units
        first: list[int] = []
        rows: list[int] = []
        box: list[Box] = []
        xr: list[int] = []
        parent: list[int] = []
        for i, (f, n, b) in enumerate(zip(u.first, u.rows, u.box or [_NO_BOX] * len(u))):
            if n <= t:
                starts = [0]
            else:
                full = (n - t) // stride + 1
                starts = [j * stride for j in range(full)]
                covered = (full - 1) * stride + t
                if n - covered >= t / 2 and n > covered:
                    starts.append(n - t)
            for s0 in starts:
                first.append(f + s0)
                rows.append(min(t, n - s0))
                box.append(b)
                parent.append(i)
                if u.extra_row is not None:
                    xr.append(u.extra_row[i])
        units = ClipUnits(
            first,
            rows,
            None if u.box is None else box,
            xr if u.extra_row is not None else None,
            parent,
        )
        return replace(self, units=units, window_stride=None)

    def _units_wire(self, reads: bool = True) -> list[tuple[int, int, Box]]:
        """The units for the image engine; `reads`: it decodes them, so each needs its box.

        Raises:
            ValueError: The engine reads whole images whose sizes the dataset does not record."""
        u = self.units
        if u.box is None and reads:
            raise ValueError(
                "forebay.Image: these units read whole images, and the dataset records no sizes of "
                "them: give it columns width and height, or crop the images to a box with "
                "transform(forebay.CropBox(...), ...)"
            )
        return list(zip(u.first, u.rows, u.box or [_NO_BOX] * len(u)))
