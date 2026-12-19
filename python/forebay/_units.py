"""Units from data: what one sample of a plan is, computed from the dataset's annotation sets and columns.

Private until the API switch, where `forebay.Rows(within=, crop=)` and `forebay.Clips(within=, crop=, per_row=,
align=forebay.Align.EVEN, views=)` carry these options. Each spec compiles, from the manifest alone, into the unit
table the engines read today: a video engine's [`UnitTable`][forebay.UnitTable] (each unit's row, span and crop box,
read natively per sample) or the image engine's [`ClipUnits`][forebay.ClipUnits] (one-frame clips of a box of an
image row). No media is read.

- `within=` names an annotation set of spans (`Annotator.from_table(start=, end=)`): one sample (or `per_row` clips)
  per span instead of per row.
- `crop=` names a box, as four numeric columns `<crop>_x0`, `<crop>_y0`, `<crop>_x1`, `<crop>_y1` in source pixels:
  the span set's columns with `within=`, else the dataset's.
- `views=` ([`ThreeCrop`][forebay._units.ThreeCrop] or [`CentreCrop`][forebay._units.CentreCrop]) adds spatial
  views: each clip becomes one unit per view, with the view's square box.
- `Placement.EVEN` places `per_row` clips at the centres of equal parts of each span, leaving room for the clip
  (mmaction2's `SampleFrames(test_mode=True)`); `Placement.RANDOM` repeats each span `per_row` times, each clip at
  its own random start.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from forebay import ClipUnits, Dataset, Pack, UnitTable

#: The four columns of a box named `crop`, in order: x0, y0, x1, y1 (source pixels).
BOX_AXES = ("x0", "y0", "x1", "y1")


class Placement(Enum):
    """Where a span's clips go."""

    RANDOM = "random"
    """`per_row` clips per span, each at its own random start."""
    EVEN = "even"
    """`per_row` clips at the centres of equal parts of the span (test-time evaluation)."""


@dataclass(frozen=True)
class ThreeCrop:
    """Three square views per clip.

    Each is the size of the short side after scaling it to `short`: the first, last and centre positions along the
    long side (mmaction2's `ThreeCrop` after `Resize(-1, short)`)."""

    short: int


@dataclass(frozen=True)
class CentreCrop:
    """One square view per clip: the centre, the size of the short side after scaling it to `short`."""

    short: int


@dataclass(frozen=True)
class Rows:
    """One sample per row, or per span of the annotation set `within`, cropped to the box `crop`."""

    within: str | None = None
    crop: str | None = None


@dataclass(frozen=True)
class Clips:
    """Clips of `frames` frames at `stride` (or at `fps`), per row or per span of `within`.

    Each span gets `per_row` clips placed by `placement`, cropped to the box `crop` or cut into `views`. `frames`
    may be a tuple of frame-count tiers (a media plan's, `forebay._media`): each video's clip has the longest tier
    its frames hold at the clip's spacing, and a video shorter than every tier is not used.

    Raises:
        ValueError: A count is below 1, both `crop` and `views` are given, or both `stride` and `fps`."""

    frames: int | tuple[int, ...]
    stride: int = 1
    per_row: int = 1
    placement: Placement = Placement.RANDOM
    within: str | None = None
    crop: str | None = None
    views: ThreeCrop | CentreCrop | None = None
    column: str = "media"
    #: Frames at this rate, whatever each video's own (`None`: at `stride`).
    fps: float | None = None

    def __post_init__(self) -> None:
        if min(self.tiers) < 1 or self.stride < 1 or self.per_row < 1:
            raise ValueError(f"Clips(frames={self.frames}, stride={self.stride}, per_row={self.per_row}): at least 1")
        if self.crop is not None and self.views is not None:
            raise ValueError("Clips: give crop= (a box per span) or views= (boxes per clip), not both")
        if self.fps is not None and (self.stride != 1 or self.fps <= 0):
            raise ValueError(f"Clips(fps={self.fps}): a positive rate, without stride=")

    @property
    def tiers(self) -> tuple[int, ...]:
        """The clip's frame counts, longest first (one for a fixed count)."""
        f = self.frames
        return tuple(sorted(set(f), reverse=True)) if isinstance(f, tuple) else (f,)

    def frames_held(self, frames: Any, fps: Any) -> Any:
        """The frames a clip at this spacing can take from videos of `frames` frames at `fps` (arrays).

        A clip of `n` frames fits when its last frame falls on or before the video's: `(n - 1) * stride <=
        frames - 1`, or `(n - 1) / self.fps <= (frames - 1) / fps` (the video engine's rule)."""
        f = np.asarray(frames, np.float64)
        if self.fps is None:
            held = np.floor((f - 1) / self.stride) + 1
        else:
            held = np.floor((f - 1) * self.fps / np.maximum(np.asarray(fps, np.float64), 1e-9) + 1e-9) + 1
        return np.where(f >= 1, held, 0).astype(np.int64)


def box_columns(crop: str) -> tuple[str, ...]:
    """The four columns of box `crop`."""
    return tuple(f"{crop}_{a}" for a in BOX_AXES)


def _boxes(source: dict[str, Any] | Any, crop: str, at: np.ndarray, what: str) -> list[tuple[float, float, float, float]]:
    """Box `crop` of the entries `at` of `source` (a span set, or the dataset's attributes)."""
    cols = box_columns(crop)
    missing = [c for c in cols if c not in source]
    if missing:
        raise ValueError(f"crop={crop!r}: {what} has no column {missing[0]!r} (a box is the columns "
                         f"{', '.join(cols)})")
    xs = [np.asarray(source[c], float)[at] for c in cols]
    x0, y0, x1, y1 = xs
    return [(float(x0[i]), float(y0[i]), float(x1[i]), float(y1[i])) for i in range(len(at))]


def _spans(ds: Dataset | Pack, within: str | None, attrs: Any) -> tuple[dict[str, Any] | None, np.ndarray,
                                                                         np.ndarray, np.ndarray]:
    """(the span set or None, each span's row, start, end in seconds); whole rows span [0, frames / fps)."""
    if within is None:
        if "frames" not in attrs or "fps" not in attrs:
            raise ValueError(f"{ds.uri}: whole-row clips need the manifest's frames and fps columns")
        n = np.asarray(attrs["frames"], float)
        return None, np.arange(len(n)), np.zeros(len(n)), n / np.asarray(attrs["fps"], float)
    if within not in attrs.intervals:
        raise ValueError(f"within={within!r}: no annotation set of spans of that name (have {sorted(attrs.intervals)})")
    it = attrs.intervals[within]
    return it, np.asarray(it["row"], np.int64), np.asarray(it["start"], float), np.asarray(it["end"], float)


def _view_boxes(views: ThreeCrop | CentreCrop, w: int, h: int) -> list[tuple[float, float, float, float]]:
    """The views' boxes in source pixels of a `w` x `h` frame."""
    short = views.short
    sc = short / min(w, h)
    rw, rh = int(w * sc + 0.5), int(h * sc + 0.5)
    step = ((rw if rh == short else rh) - short) // 2
    along = [0, 2 * step, step] if isinstance(views, ThreeCrop) else [step]
    out = []
    for d in along:
        x, y = (d, 0) if rh == short else (0, d)
        out.append((x / sc, y / sc, (x + short) / sc, (y + short) / sc))
    return out


def unit_table(ds: Dataset | Pack, clips: Clips) -> UnitTable:
    """The video engine's unit table of `clips` over `ds`, from the manifest and annotation sets alone.

    Units run span by span (row by row without `within=`), each span's clips in time order and each clip's views
    in order, so a unit's view number is `clip * views + view`.

    Raises:
        ValueError: A named set or column is missing, or views need frame sizes the dataset does not record."""
    import forebay
    from forebay import _forebay

    attrs = forebay.Pipeline(forebay.Plan(ds, global_batch_size=1)).video(column=clips.column).attributes()
    it, row, start, end = _spans(ds, clips.within, attrs)
    fps = np.asarray(attrs["fps"], float) if "fps" in attrs else None
    sizes = None
    if clips.views is not None:
        wh = _forebay.size_columns(clips.column, list(attrs.values))
        if wh is None:
            raise ValueError(f"views=: the dataset records no frame sizes of video column {clips.column!r}")
        sizes = (np.asarray(attrs[wh[0]], np.int64), np.asarray(attrs[wh[1]], np.int64))
    crops = None
    if clips.crop is not None:
        crops = (_boxes(it, clips.crop, np.arange(len(row)), f"annotation set {clips.within!r}") if it is not None
                 else _boxes(attrs, clips.crop, row, "the dataset"))
    vid: list[int] = []
    st: list[float] = []
    en: list[float] = []
    box: list[tuple[float, float, float, float]] = []
    if len(clips.tiers) > 1:
        raise ValueError("unit_table: frame-count tiers are a media plan's (forebay._media)")
    frames = clips.tiers[0]
    span_frames = frames * clips.stride
    for i, (r, a, b) in enumerate(zip(row.tolist(), start.tolist(), end.tolist())):
        views = (_view_boxes(clips.views, int(sizes[0][r]), int(sizes[1][r])) if clips.views is not None
                 and sizes is not None else [crops[i] if crops is not None else None])
        if clips.placement is Placement.EVEN:
            if fps is None:
                raise ValueError("Placement.EVEN needs the manifest's fps column")
            f = float(fps[r])
            n = int(round((b - a) * f))
            avg = (n - span_frames + 1) / clips.per_row
            offs = [int(k * avg + avg / 2) if n > span_frames - 1 else 0 for k in range(clips.per_row)]
            # (exactly the clip: no slack to draw a start in)
            spans = [(a + o / f, a + (o + (frames - 1) * clips.stride + 1) / f) for o in offs]
        else:
            spans = [(a, b)] * clips.per_row
        for s0, s1 in spans:
            for v in views:
                vid.append(int(r))
                st.append(s0)
                en.append(s1)
                if v is not None:
                    box.append(v)
    return forebay.UnitTable(tuple(vid), tuple(st), tuple(en), tuple(box) if box else None)


def clip_units(ds: Dataset | Pack, rows: Rows) -> ClipUnits:
    """The image engine's one-frame clip units of `rows` over `ds`.

    One unit per row, or per span of `within=`, each the box `crop` of its row's image.

    Raises:
        ValueError: `crop` is not given (a one-frame clip unit is a box), or a named set or column is missing."""
    import forebay

    if rows.crop is None:
        raise ValueError("Rows: units of image boxes need crop=")
    attrs = forebay.attributes(ds)
    if rows.within is None:
        from forebay.annotations import dataset_rows

        at = np.arange(dataset_rows(ds))
        boxes = _boxes(attrs, rows.crop, at, "the dataset")
        first = at
    else:
        if rows.within not in attrs.intervals:
            raise ValueError(f"within={rows.within!r}: no annotation set of that name (have {sorted(attrs.intervals)})")
        it = attrs.intervals[rows.within]
        first = np.asarray(it["row"], np.int64)
        boxes = _boxes(it, rows.crop, np.arange(len(first)), f"annotation set {rows.within!r}")
    return forebay.ClipUnits(first=first, rows=np.ones(len(first), np.int64), box=boxes)


def even_views(ds: Dataset | Pack, clips: int, views: ThreeCrop | CentreCrop, frames: int, stride: int,
               column: str) -> UnitTable:
    """The units of test-time multi-view evaluation.

    `clips` clips per video at the centres of equal parts, each cut into `views`."""
    return unit_table(ds, Clips(frames, stride, per_row=clips, placement=Placement.EVEN, views=views, column=column))


__all__: Sequence[str] = ("Placement", "ThreeCrop", "CentreCrop", "Rows", "Clips", "unit_table", "clip_units",
                          "even_views", "box_columns")
