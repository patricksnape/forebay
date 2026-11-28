"""Image clips: video frames stored as image rows in order, read as T-frame clips by .image(clips=).

    units = fb.ClipUnits(first=[0, 120], rows=[120, 80], box=[(10, 20, 110, 140), (0, 0, 64, 64)])
    p.image(size=256, clips=fb.Clips(8, units, jitter=(0.1, 0.05)))

The plan's items are then units; each becomes `frames` consecutive rows at a random start, cropped around
the unit's box (only the box is decoded). `window_stride` instead splits every unit into fixed T-row
windows; `extra` delivers another blob column (e.g. optical flow) per clip."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from forebay.options import Codec, DType, dtype_of


@dataclass(frozen=True)
class ClipUnits:
    """Clip units, as columns (like fb.UnitTable): per unit its first row, number of rows, crop box
    (x0, y0, x1, y1 in source pixels) and optionally the row whose `extra` column the clip delivers
    (default: each clip's first row)."""

    first: tuple
    rows: tuple
    box: tuple
    extra_row: tuple | None = None
    #: Per unit, the unit it is a window of (Clips.windowed(); None: not windowed).
    window_of: tuple | None = field(default=None, repr=False)

    def __post_init__(self):
        s = object.__setattr__
        s(self, "first", tuple(int(v) for v in self.first))
        s(self, "rows", tuple(int(v) for v in self.rows))
        s(self, "box", tuple(tuple(float(c) for c in b) for b in self.box))
        n = len(self.first)
        if len(self.rows) != n or len(self.box) != n:
            raise ValueError(f"ClipUnits: first, rows and box differ in length ({n}, {len(self.rows)}, {len(self.box)})")
        if any(len(b) != 4 for b in self.box):
            raise ValueError("ClipUnits.box: (x0, y0, x1, y1) per unit")
        if any(r < 1 for r in self.rows):
            raise ValueError("ClipUnits.rows: at least 1 row per unit")
        for name in ("extra_row", "window_of"):
            v = getattr(self, name)
            if v is not None:
                s(self, name, tuple(int(x) for x in v))
                if len(getattr(self, name)) != n:
                    raise ValueError(f"ClipUnits.{name}: one per unit")

    def __len__(self):
        return len(self.first)


@dataclass(frozen=True)
class ClipExtra:
    """Another blob column delivered with each clip as batch[blob] [B, *shape] `dtype` (e.g. optical flow
    with frames=2): codec fb.Codec.RAW, SHUFFLE_ZSTD or FBZC (forebay.encode_blob)."""

    blob: str
    dtype: DType
    shape: tuple
    codec: Codec = Codec.RAW

    def __post_init__(self):
        object.__setattr__(self, "dtype", dtype_of(self.dtype, "ClipExtra(dtype=)"))
        object.__setattr__(self, "shape", tuple(int(v) for v in self.shape))
        Codec.of_any(self.codec, "ClipExtra(codec=)", (Codec.RAW, Codec.SHUFFLE_ZSTD, Codec.FBZC))

    def _wire(self):
        """(blob, decoded bytes, codec, element bytes) for the image lane."""
        import numpy as np

        el = np.dtype(self.dtype.value).itemsize
        return (self.blob, math.prod(self.shape) * el, self.codec.value, el)


@dataclass(frozen=True)
class Clips:
    """.image(clips=): `frames` (T) consecutive rows per clip over `units` (fb.ClipUnits), the crop box
    jittered by `jitter` (size, shift: fractions of the box, as .video(crop_jitter=)). batch["image"] is
    uint8 [B, T, 3, H, W]; batch["row"], batch["crop"] are [B, T(, 4)], batch["unit"] [B].

    window_stride: split every unit into T-row windows every `window_stride` rows (window_stride=frames:
    back to back). A remainder of at least T / 2 rows gets a last window ending at the unit's end; a unit
    shorter than T is one window. Each window is a unit with a fixed start, so a long unit contributes
    len / stride clips per epoch and a window plan reads only the frames its clips show (overlapping
    windows share their rows' bytes). None: one clip per unit at a random start.

    extra: a fb.ClipExtra column delivered per clip (from units.extra_row, else each clip's first row)."""

    frames: int
    units: ClipUnits
    jitter: tuple = (0.0, 0.0)
    window_stride: int | None = None
    extra: ClipExtra | None = None

    def __post_init__(self):
        if not isinstance(self.units, ClipUnits):
            raise TypeError(f"Clips(units=): expected fb.ClipUnits (got {type(self.units).__name__})")
        if self.extra is not None and not isinstance(self.extra, ClipExtra):
            raise TypeError(f"Clips(extra=): expected fb.ClipExtra or None (got {type(self.extra).__name__})")
        if int(self.frames) < 1:
            raise ValueError("Clips(frames=): at least 1")
        object.__setattr__(self, "frames", int(self.frames))
        object.__setattr__(self, "jitter", tuple(float(v) for v in self.jitter))
        if len(self.jitter) != 2:
            raise ValueError("Clips(jitter=): (size, shift)")
        if self.window_stride is not None and int(self.window_stride) < 1:
            raise ValueError("Clips(window_stride=): at least 1 row")

    def windowed(self) -> Clips:
        """These clips with each unit split into its windows (window_stride None: unchanged). The result
        has window_stride None and units.window_of set."""
        if self.window_stride is None:
            return self
        t, stride, u = self.frames, int(self.window_stride), self.units
        first, rows, box, xr, parent = [], [], [], [], []
        for i, (f, n, b) in enumerate(zip(u.first, u.rows, u.box)):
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
        units = ClipUnits(first, rows, box, xr if u.extra_row is not None else None, parent)
        return replace(self, units=units, window_stride=None)

    def _units_wire(self):
        return [(a, n, b) for a, n, b in zip(self.units.first, self.units.rows, self.units.box)]
