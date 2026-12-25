"""What one sample of a plan is (`Plan(units=)`), and how samples are batched (`Plan(batching=)`).

The plan owns each sample's address: its row, plus where in the row it is (a clip's frames, a span
of audio, a patch of an array, a token window). Every address is computed from the dataset's
manifest and indexes alone (video durations and keyframes, volume label indexes, array shapes,
document token counts), so a plan can be counted and inspected before any source exists:

```python
plan = forebay.Plan(ds, global_batch_size=8, seed=0, units=forebay.Clips(frames=16, fps=8))
plan.samples(epoch=0), plan.steps(epoch=0)
plan.view(steps=100).sql("SELECT row, COUNT(*) FROM samples GROUP BY row")
```

| `units=` | One sample is | Sources that read it |
|---|---|---|
| [`Rows`][forebay.Rows] (default) | a row, or a region of one | any |
| [`Clips`][forebay.Clips] | a window along a row's time | `Video`, `Image` (frame rows), `Tensor` |
| [`Spans`][forebay.Spans] | a window of audio | `Audio` |
| [`Patches`][forebay.Patches] | a patch of an image, volume or array | `Image`, `Tensor` |
| [`TokenWindows`][forebay.TokenWindows] | a token-stream window, or packed documents | `Tokens` |

`batching=` takes [`Buckets`][forebay.Buckets] or a [`Budget`][forebay.Budget].
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from forebay.options import Align, DocumentOrder, DocumentPacking, Short, check_option

if TYPE_CHECKING:
    from forebay._typing import NDArray

#: The four columns of a box named `crop`, in order: x0, y0, x1, y1 (source pixels).
BOX_AXES = ("x0", "y0", "x1", "y1")


def box_columns(crop: str) -> tuple[str, ...]:
    """The four columns of box `crop`: `<crop>_x0`, `<crop>_y0`, `<crop>_x1`, `<crop>_y1`."""
    return tuple(f"{crop}_{a}" for a in BOX_AXES)


@dataclass(frozen=True)
class ThreeViews:
    """Three square views per clip, for `Clips(views=)`.

    Each is the size of the short side after scaling it to `short`: the first, last and centre
    positions along the long side (mmaction2's `ThreeCrop` after `Resize(-1, short)`).

    Args:
        short: The short side the views are measured at."""

    short: int


@dataclass(frozen=True)
class CenterView:
    """One square view per clip, for `Clips(views=)`: the center.

    It is the size of the short side scaled to `short`.

    Args:
        short: The short side the view is measured at."""

    short: int


@dataclass(frozen=True)
class Tile:
    """Cut each row, span of `within=` or run of frame rows into equal windows (`Clips(tile=)`).

    ```python
    # 2-second windows of every video, back to back.
    clips = forebay.Clips(frames=16, tile=forebay.Tile(2.0))
    plan = forebay.Plan(ds, global_batch_size=8, units=clips)
    # Every pair of consecutive frames of each scene's frame rows (optical flow): windows of 2 rows,
    # one per row.
    clips = forebay.Clips(frames=2, group="scene", tile=forebay.Tile(frames=2, stride=1))
    plan = forebay.Plan(ds, global_batch_size=6, units=clips)
    ```

    Each window is a unit a clip is drawn from, so long videos give more samples per epoch than
    short ones, and windows of the clip's own length place every clip exactly. Videos are cut in
    seconds, frame rows (`Clips(group=)`) in frames. A row, span or run shorter than a window is one
    window.

    Args:
        seconds: For videos: the length of a window, in seconds.
        stride: The distance between the starts of two windows, in seconds (videos) or frames (frame
            rows). `None` places them back to back; less than the window's length overlaps them.
        min_tail: The shortest remainder, in seconds or frames, that gets a window of its own. That
            window ends at the end of the row, span or run. `None` means half a window.
        frames: For frame rows: the length of a window, in frames (rows).

    Raises:
        ValueError: Neither or both of `seconds` and `frames` are given, or a length is not
            positive."""

    seconds: float | None = None
    _: KW_ONLY
    stride: float | None = None
    min_tail: float | None = None
    frames: int | None = None

    def __post_init__(self) -> None:
        if (self.seconds is None) == (self.frames is None):
            raise ValueError(
                "Tile: give seconds= (windows of videos) or frames= (windows of frame rows)"
            )
        length = self.seconds if self.seconds is not None else float(self.frames or 0)
        if not length > 0 or (self.stride is not None and not self.stride > 0):
            raise ValueError(
                f"Tile(seconds={self.seconds}, frames={self.frames}, "
                f"stride={self.stride}): lengths are "
                "positive"
            )
        if self.frames is not None:
            object.__setattr__(self, "frames", int(self.frames))


@dataclass(frozen=True)
class RowOffsets:
    """Read a column at a sample's neighbour rows: `deltas` rows from its own, within its `group`.

    ```python
    # The state at the previous and current frame, and the next 16 actions, within each episode.
    forebay.Fields("observation.state", rows=forebay.RowOffsets([-1, 0], group="episode_index"))
    ```

    Neighbours are taken in logical episode order: the rows of each group in the order of the column
    `order`, or in the dataset's row order without it (each group's rows must then be contiguous). A
    neighbour past either end of its group repeats the group's edge row and is marked in
    `batch[forebay.keys.is_pad_of(name)]`. This reproduces LeRobot's `delta_timestamps`.

    Args:
        deltas: The rows to take, relative to the sample's.
        group: The column grouping rows into episodes.
        order: The column ordering each group's rows. `None` keeps the dataset's row order.

    Raises:
        ValueError: No delta is given."""

    deltas: tuple[int, ...]
    group: str
    _: KW_ONLY
    order: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "deltas", tuple(int(d) for d in self.deltas))
        if not self.deltas:
            raise ValueError("RowOffsets: give at least one delta")


@dataclass(frozen=True)
class RowAt:
    """Read a column at the row each sample's row names: `Tensor(rows=forebay.RowAt("flow_row"))`.

    ```python
    # The flow of each pair of frames, stored once on another pass's row of the same pair.
    forebay.Tensor("flow", rows=forebay.RowAt("flow_row"))
    ```

    `column` holds, on each row, the number of the row to read instead (an integer column of the
    dataset). A sample of clips of frame rows (`Clips(group=)`) reads the row its clip's window
    starts on names. Which samples exist does not change.

    Args:
        column: The integer column naming the row to read."""

    column: str


@dataclass(frozen=True)
class Rows:
    """One sample per row, or per region of an annotation set (the default unit).

    ```python
    plan = forebay.Plan(ds, global_batch_size=256)  # one sample per row
    # One sample per face, cropped to it.
    plan = forebay.Plan(ds, global_batch_size=32, units=forebay.Rows(within="faces", crop="box"))
    ```

    Args:
        within: An annotation set of regions (`Annotator.from_table(box=)`): one sample per region
            instead of per row. A region inherits its row's columns.
        crop: A box, as four numeric columns `<crop>_x0`, `<crop>_y0`, `<crop>_x1`, `<crop>_y1` in
            source pixels (of the region set with `within=`, else of the dataset): an `Image` source
            decodes only the box.
        jitter: With `crop=`, a random change of each box: `(scale, shift)`, the largest relative
            change of its size and of its centre, drawn per sample.

    Raises:
        ValueError: `within=` without `crop=`, or a jitter below 0."""

    within: str | None = None
    _: KW_ONLY
    crop: str | None = None
    jitter: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "jitter", (float(self.jitter[0]), float(self.jitter[1])))
        if self.within is not None and self.crop is None:
            raise ValueError(f"Rows(within={self.within!r}): regions are boxes: give crop= too")
        if min(self.jitter) < 0 or (self.crop is None and self.jitter != (0.0, 0.0)):
            raise ValueError("Rows(jitter=): (scale, shift) of at least 0, with crop=")


@dataclass(frozen=True)
class RandomRows:
    """One sample per group of rows, such as a scene: random rows of the group, drawn each time.

    ```python
    # Each step draws a number of frames from 2 to 24, and reads the scenes that 48 frames allow.
    plan = forebay.Plan(ds, global_batch_size=24,
                        units=forebay.RandomRows("scene", count=(2, 24), max_rows=48))
    ```

    Every output gains an axis: an image batch is `[samples, rows, 3, height, width]`, a field
    `[samples, rows]`. An epoch reads every group once. The rows of a sample are all different,
    unless its group has fewer than the step takes or `replacement` is set. A row that cannot be
    read is replaced by another of the same sample.

    Transforms draw for each row. `.map` functions receive the batch with its samples' axis.

    Args:
        group: The column that names each row's group.
        count: The rows per sample, or `(fewest, most)`: each step draws one number from that range,
            the same on every rank.
        max_rows: The most rows in one rank's batch. A step whose samples have many rows then has
            fewer samples than `Plan.local_batch_size`. `None`: every step has as many samples.
        replacement: Draw each row of a sample from the whole group, as NumPy's
            `choice(replace=True)` does, so that a sample can hold a row more than once.

    Raises:
        ValueError: `count` is not a positive number or range, or `max_rows` is below it."""

    group: str
    _: KW_ONLY
    count: int | tuple[int, int]
    max_rows: int | None = None
    replacement: bool = False

    def __post_init__(self) -> None:
        low, high = (self.count, self.count) if isinstance(self.count, int) else self.count
        if not 1 <= low <= high:
            raise ValueError(f"RandomRows(count={self.count}): a number, or (fewest, most), from 1")
        if self.max_rows is not None and self.max_rows < high:
            raise ValueError(
                f"RandomRows(max_rows={self.max_rows}): a sample can have {high} rows (count=)"
            )

    @property
    def _range(self) -> tuple[int, int]:
        """`count` as `(fewest, most)`."""
        return (self.count, self.count) if isinstance(self.count, int) else self.count


@dataclass(frozen=True)
class Clips:
    """Windows along a row's time axis: clips of video frames, or of frames stored as image rows.

    ```python
    # 16 frames at 8 fps from a random point in each video.
    plan = forebay.Plan(ds, global_batch_size=8, units=forebay.Clips(frames=16, fps=8))
    # Two clips per annotated action, evenly placed (test-time evaluation), three views each.
    clips = forebay.Clips(
        frames=16, per_row=2, align=forebay.Align.EVEN, within="actions",
        views=forebay.ThreeViews(224),
    )
    plan = forebay.Plan(ds, global_batch_size=6, shuffle=forebay.Shuffle.NONE, units=clips)
    ```

    By default a clip is `frames` consecutive frames from a random start. Choose other frames with
    one of `stride`, `fps`, `offsets`, `spread` or `whole`. Which part of a row a clip may come from
    is `within=` (an annotation set of spans), `tile=` (windows of equal length) or `cover=` (every
    frame once). A source decodes exactly the clip the plan names, seeking to the nearest keyframe.

    Frames stored as image rows (one row per frame, with a column naming each row's video or track)
    are clips over runs of rows: `Clips(frames=8, group="track", crop="box")`.

    Args:
        frames: The frames per clip. A tuple of counts makes frame-count tiers: each video's clip
            takes the longest tier its frames hold, a video shorter than every tier is not used, and
            an image row is a one-frame clip (joint image and video training; batch them with
            `Buckets(batch=)`).
        stride: Take every `stride`-th source frame.
        fps: Take frames at this rate, whatever the video's own. Not with `stride`.
        offsets: The frames' times from the clip's start (or from `at`), in seconds: one per frame.
        spread: Spread the frames evenly over this many seconds.
        whole: Read every frame of the row or span.
        align: Where clips start. `Align.RANDOM` anywhere, `KEYFRAME` on keyframes, and `EVEN` at
            the centres of `per_row` equal parts of the span (test-time evaluation).
        short: What to do with a video shorter than the clip: `Short.PAD` repeats the last frame,
            `SKIP` takes the next sample instead.
        per_row: Clips per row or span, each its own sample.
        within: An annotation set of spans (`Annotator.from_table(start=, end=)`): clips of the
            spans instead of the whole rows. A span inherits its row's columns.
        tile: Cut each row or span into windows of equal length ([`Tile`][forebay.Tile]), each a
            sample.
        cover: Cut each video into back-to-back clips of `frames` frames that cover every frame
            exactly once, read whole (evaluation over whole videos; a video's last clip is padded,
            marked -1 in `batch["frame"]`). With `group=`, each run of frame rows is cut into
            back-to-back clips of `frames` rows (a remainder of at least half a clip gets a last
            clip that ends at the run's end).
        crop: A box, as four numeric columns `<crop>_x0` .. `<crop>_y1` in source pixels (of the
            span set with `within=`, else of the dataset): each clip is cropped to it.
        views: Spatial views ([`ThreeViews`][forebay.ThreeViews] or
            [`CenterView`][forebay.CenterView]): each clip becomes one sample per view.
        jitter: With `crop=`, a random change of each box: `(scale, shift)`, drawn per sample.
        at: A column of each row's time in its video, in seconds: one clip per row, its frames at
            `at + offsets`. Rows of one video are its frames, each naming the shared video
            (LeRobot).
        clamp: With `at=`, a column grouping rows into episodes: a frame before the episode's first
            row or after its last repeats that edge frame and is marked -1 in `batch["frame"]`.
        group: For frames stored as image rows: the column that names each row's video or track.
            Each run of consecutive rows with one value is a unit that clips are drawn from.
        column: The video column whose frame counts, rates and sizes place the clips.

    Raises:
        ValueError: A count is below 1, or options that exclude each other are combined."""

    frames: int | tuple[int, ...] = 16
    _: KW_ONLY
    stride: int | None = None
    fps: float | None = None
    offsets: tuple[float, ...] | None = None
    spread: float | None = None
    whole: bool = False
    align: Align = Align.RANDOM
    short: Short = Short.PAD
    per_row: int = 1
    within: str | None = None
    tile: Tile | None = None
    cover: bool = False
    crop: str | None = None
    views: ThreeViews | CenterView | None = None
    jitter: tuple[float, float] = (0.0, 0.0)
    at: str | None = None
    clamp: str | None = None
    group: str | None = None
    column: str = "media"

    def __post_init__(self) -> None:
        s = object.__setattr__
        if isinstance(self.frames, (list, tuple)):
            s(self, "frames", tuple(int(f) for f in self.frames))
        s(self, "align", Align.of(self.align, "Clips(align=)"))
        s(self, "short", Short.of(self.short, "Clips(short=)"))
        s(self, "jitter", (float(self.jitter[0]), float(self.jitter[1])))
        if self.offsets is not None:
            s(self, "offsets", tuple(float(x) for x in self.offsets))
        check_option(self.tile, (Tile, type(None)), "Clips(tile=)")
        check_option(self.views, (ThreeViews, CenterView, type(None)), "Clips(views=)")
        if min(self.tiers) < 1 or (self.stride is not None and self.stride < 1) or self.per_row < 1:
            raise ValueError(
                f"Clips(frames={self.frames}, stride={self.stride}, "
                f"per_row={self.per_row}): at least 1"
            )
        if self.stride is not None and self.fps is not None:
            raise ValueError("Clips: give stride= or fps=, not both")
        if self.fps is not None and not self.fps > 0:
            raise ValueError(f"Clips(fps={self.fps}): a positive rate")
        if self.offsets is not None and (len(self.tiers) > 1 or len(self.offsets) != self.tiers[0]):
            raise ValueError(f"Clips(offsets=): one offset per frame ({self.frames} frames)")
        if self.at is not None and (
            self.offsets is None
            or self.within is not None
            or self.per_row != 1
            or self.views is not None
            or self.tile is not None
        ):
            raise ValueError(
                "Clips(at=): anchors one clip per row at offsets= "
                "(no within=, tile=, per_row= or views=)"
            )
        if self.clamp is not None and self.at is None:
            raise ValueError("Clips(clamp=): clamps the episodes of anchored clips: give at= too")
        if self.crop is not None and self.views is not None:
            raise ValueError(
                "Clips: give crop= (a box per span) or views= (boxes per clip), not both"
            )
        if min(self.jitter) < 0 or (
            self.crop is None and self.group is None and self.jitter != (0.0, 0.0)
        ):
            raise ValueError("Clips(jitter=): (scale, shift) of at least 0, with crop=")
        froms = [
            n
            for n, v in (
                ("within", self.within),
                ("tile", self.tile),
                ("cover", self.cover or None),
                ("at", self.at),
            )
            if v is not None
        ]
        if len(froms) > 1 and froms != ["within", "tile"]:
            raise ValueError(
                f"Clips: {' and '.join(froms)} both say which part of a row clips come from"
            )
        if self.align is Align.EVEN and (self.at is not None or self.cover):
            raise ValueError(
                "Clips(align=forebay.Align.EVEN) places per_row clips in each span: "
                "not with at= or cover="
            )
        if self.group is not None and (
            self.within is not None or self.at is not None or self.views is not None
        ):
            raise ValueError(
                "Clips(group=): clips of image rows come from runs of the group column (tile= cuts "
                "each run into windows, cover= into back-to-back clips)"
            )
        if self.tile is not None and (self.tile.frames is None) != (self.group is None):
            raise ValueError(
                "Clips(tile=): a video's windows are in seconds (forebay.Tile(seconds)), "
                "frame rows' (Clips(group=)) in frames (forebay.Tile(frames=))"
            )

    @property
    def tiers(self) -> tuple[int, ...]:
        """The clip's frame counts, longest first (one for a fixed count)."""
        f = self.frames
        return tuple(sorted(set(f), reverse=True)) if isinstance(f, tuple) else (f,)

    @property
    def tiered(self) -> bool:
        """Whether `frames` gives frame-count tiers (a media plan of image and video rows)."""
        return isinstance(self.frames, tuple)

    def frames_held(self, frames: Any, fps: Any) -> NDArray:
        """The frames a clip at this spacing takes from videos of `frames` frames at `fps` (arrays).

        A clip of `n` frames fits when its last frame falls on or before the video's:
        `(n - 1) * stride <= frames - 1`, or `(n - 1) / self.fps <= (frames - 1) / fps` (the video
        engine's rule)."""
        f = np.nan_to_num(np.asarray(frames, np.float64))
        if self.fps is None:
            held = np.floor((f - 1) / (self.stride or 1)) + 1
        else:
            rate = np.maximum(np.nan_to_num(np.asarray(fps, np.float64)), 1e-9)
            held = np.floor((f - 1) * self.fps / rate + 1e-9) + 1
        out: NDArray = np.where(f >= 1, held, 0).astype(np.int64)
        return out


@dataclass(frozen=True)
class Spans:
    """Windows along a row's audio.

    ```python
    # A random 4 s of each row.
    plan = forebay.Plan(ds, global_batch_size=32, units=forebay.Spans(seconds=4.0))
    # Whole rows, by duration.
    plan = forebay.Plan(ds, global_batch_size=32, units=forebay.Spans(max_seconds=20.0),
                        batching=forebay.Buckets(seconds=[5, 10, 20]))
    ```

    Args:
        seconds: The length of each span, from a random start. `None` reads whole rows, padded to
            the batch's longest.
        max_seconds: The longest whole row read; longer ones are cut.

    Raises:
        ValueError: A length is not positive."""

    seconds: float | None = None
    _: KW_ONLY
    max_seconds: float = 30.0

    def __post_init__(self) -> None:
        if (self.seconds is not None and not self.seconds > 0) or not self.max_seconds > 0:
            raise ValueError(
                f"Spans(seconds={self.seconds}, max_seconds={self.max_seconds}): positive lengths"
            )


@dataclass(frozen=True)
class Anywhere:
    """Place patches uniformly at random, for `Patches(at=)` (the default).

    A patch lies wholly inside an image. In a volume it is centred on a random voxel."""


@dataclass(frozen=True)
class Point:
    """Centre each image's crop on a point the dataset records, such as a camera's principal point.

    ```python
    # Crops of the output's shape, centred on the columns cx and cy.
    crop = forebay.RandomResizedCrop(224, ratio=None, at=forebay.Point("cx", "cy"))
    ```

    For `RandomResizedCrop(at=)` and `Patches(at=)`. A crop that would reach past the image shrinks
    around the point, so a point at the image's edge gives a crop of a pixel or two; a patch, which
    keeps its size, moves inside.

    Args:
        x: The numeric column of the point's distance from the image's left edge, in pixels.
        y: The column of its distance from the top edge."""

    x: str
    y: str


@dataclass(frozen=True)
class Foreground:
    """Centre a share of the patches on the foreground of a label column, for `Patches(at=)`.

    `fraction` of the patches are centred on a voxel whose label is above 0 and the rest on
    background (MONAI's `RandCropByPosNegLabel`: its `pos=1, neg=1` is `fraction=0.5`). The centres
    are drawn from the label index written at ingest, so no volume is read to place them.

    Args:
        column: The label column.
        fraction: The share of patches centred on foreground.

    Raises:
        ValueError: `fraction` is outside `[0, 1]`."""

    column: str = "label"
    _: KW_ONLY
    fraction: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError(f"Foreground(fraction={self.fraction}): a share in [0, 1]")


@dataclass(frozen=True)
class ByClass:
    """Centre patches on the classes of a label column, drawn by weight, for `Patches(at=)`.

    A class is drawn with `weights`, indexed by label value (0 = background), then a voxel of that
    class (MONAI's `RandCropByLabelClasses` with `ratios=`). Classes a volume lacks are left out.

    Args:
        column: The label column.
        weights: One weight per label value, from 0.

    Raises:
        ValueError: No weight is given, or one is negative."""

    column: str = "label"
    _: KW_ONLY
    weights: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "weights", tuple(float(w) for w in self.weights))
        if not self.weights or min(self.weights) < 0:
            raise ValueError("ByClass(weights=): one weight of at least 0 per label value")


@dataclass(frozen=True)
class Grid:
    """Place patches on a regular grid, for `Patches(at=)`: every patch once per epoch.

    Along each axis the patches start at `0, stride, 2 * stride, ...` while they fit.

    Args:
        stride: The step between patches, one entry per axis or one number for all. `None` (or a
            `None` entry) is the patch's size: patches side by side, without overlap.

    Raises:
        ValueError: An entry is below 1."""

    _: KW_ONLY
    stride: tuple[int | None, ...] | int | None = None

    def __post_init__(self) -> None:
        st = self.stride
        if isinstance(st, Sequence):
            st = tuple(None if x is None else int(x) for x in st)
            object.__setattr__(self, "stride", st)
        if any(x is not None and x < 1 for x in (st if isinstance(st, tuple) else (st,))):
            raise ValueError(f"Grid(stride={self.stride}): entries of at least 1")


@dataclass(frozen=True)
class Patches:
    """Patches cut from each row's image, volume or array: each patch a sample.

    ```python
    # Four random 256 x 256 patches of every image, at its own resolution.
    units = forebay.Patches((256, 256), per_row=4)
    # Boxes of a volume, half of them centred on foreground.
    units = forebay.Patches((96, 96, 96), per_row=4, at=forebay.Foreground("label", fraction=0.5))
    # Every overlapping window of an array of (time, lat, lon).
    units = forebay.Patches((24, 64, 64), at=forebay.Grid(stride=(12, 32, 32)))
    plan = forebay.Plan(ds, global_batch_size=8, units=units)
    ```

    `at` says where the patches are, and what it takes depends on the data:

    - Images, read by [`Image`][forebay.Image]: `Anywhere`, `Point` or `Grid`.
    - Volumes ([`forebay.ingest.volumes`][forebay.ingest.volumes]), read by
      [`Tensor`][forebay.Tensor]: `Anywhere`, `Foreground` or `ByClass`.
    - A Zarr array ([`forebay.index.zarr`][forebay.index.zarr]), read by `Tensor`: `Grid`.

    Every image or array of the pipeline is cut by the same patch, so a mask matches its image. Only
    the part of the file a patch needs is decoded, where the format allows it.

    The patches of a volume, and the windows of an array, are placed when planning, so
    `plan.view()` lists them before any data is read: a volume's centres as `center_d`, `center_h`
    and `center_w`, and a window's origin on each axis as `origin_<axis>`, named after the array's
    dimensions. `where=`, weights and `forebay.Fields` read the origins too.

    Args:
        size: The patch, one entry per axis in the order of the data's shape: `(height, width)`,
            `(depth, height, width)`, or the array's axes. One number is a square or a cube. With
            `Grid` over an array, `None` takes an axis whole. A plan's patches need a size;
            `forebay.Image(select=forebay.Patches())` takes the size the dataset records.
        per_row: Random patches per row in each epoch.
        at: [`Anywhere`][forebay.Anywhere], [`Point`][forebay.Point],
            [`Foreground`][forebay.Foreground], [`ByClass`][forebay.ByClass] or
            [`Grid`][forebay.Grid].

    Raises:
        ValueError: An entry of `size`, or `per_row`, is below 1, or `per_row` is given with a
            `Grid`."""

    size: tuple[int | None, ...] | int | None = None
    _: KW_ONLY
    per_row: int = 1
    at: Anywhere | Point | Foreground | ByClass | Grid = field(default_factory=Anywhere)

    def __post_init__(self) -> None:
        check_option(self.at, (Anywhere, Point, Foreground, ByClass, Grid), "Patches(at=)")
        if isinstance(self.size, Sequence):
            size = tuple(None if x is None else int(x) for x in self.size)
            object.__setattr__(self, "size", size)
        if self.size is None and (self.per_row != 1 or self.at != Anywhere()):
            raise ValueError("Patches(per_row=, at=): give the patches' size")
        size = self.size if isinstance(self.size, tuple) else (self.size,)
        if not size or any(x is not None and x < 1 for x in size):
            raise ValueError(f"Patches({self.size}): sizes of at least 1")
        if self.per_row < 1:
            raise ValueError(f"Patches(per_row={self.per_row}): at least 1")
        if isinstance(self.at, Point) and self.per_row != 1:
            raise ValueError(
                f"Patches(per_row={self.per_row}): patches at one Point are all the same patch"
            )
        if isinstance(self.at, Grid) and self.per_row != 1:
            raise ValueError(
                f"Patches(per_row={self.per_row}): a Grid gives every patch once; per_row counts "
                "random patches"
            )
        if self.size is not None and None in size and not isinstance(self.at, Grid):
            raise ValueError(f"Patches({self.size}): None takes an axis whole, with at=Grid()")

    def _over(self, axes: int, what: str) -> tuple[int, ...]:
        """The patch over `what`, data of `axes` axes.

        Raises:
            ValueError: `size` has another number of entries, or takes an axis whole."""
        size = self.size if isinstance(self.size, tuple) else (self.size,) * axes
        out = tuple(int(x) for x in size if x is not None)
        if len(size) != axes or len(out) != axes:
            raise ValueError(f"Patches({self.size}): {what} takes {axes} sizes")
        return out

    def image(self) -> tuple[int, int]:
        """The `(height, width)` of patches of images.

        Raises:
            ValueError: `size` is not one."""
        h, w = self._over(2, "an image")
        return h, w

    def volume(self) -> tuple[int, int, int]:
        """The `(depth, height, width)` of patches of volumes.

        Raises:
            ValueError: `size` is not one."""
        d, h, w = self._over(3, "a volume")
        return d, h, w


@dataclass(frozen=True)
class TokenWindows:
    """Windows of `n` tokens of the token stream, or of whole documents packed into `n` tokens.

    ```python
    plan = forebay.Plan(ds, global_batch_size=8, seed=0, units=forebay.TokenWindows(1024))
    plan = forebay.Plan(ds, global_batch_size=8, seed=0,
                        units=forebay.TokenWindows(2048, packing=forebay.DocumentPacking(pad_id=0)))
    ```

    Each window holds `n + 1` ids: the inputs are `tokens[:, :-1]` and the targets `tokens[:, 1:]`.
    Which documents go into each window, and where it is cut, is the plan; what to deliver with the
    tokens is the `Tokens` source. The packing pool is set by `Plan(shuffle=forebay.Blocks(...))`.

    Args:
        n: The tokens per window, the inputs' length.
        packing: Fill each window with whole documents and pad the rest
            ([`DocumentPacking`][forebay.DocumentPacking]), instead of cutting the stream.
        order: The order of documents before they are cut into windows.
        column: The column of token ids.

    Raises:
        ValueError: `n` is below 1, or packing is combined with shuffled documents."""

    n: int
    _: KW_ONLY
    packing: DocumentPacking | None = None
    order: DocumentOrder = DocumentOrder.STORAGE
    column: str = "tokens"

    def __post_init__(self) -> None:
        check_option(self.packing, (DocumentPacking, type(None)), "TokenWindows(packing=)")
        check_option(self.order, (DocumentOrder,), "TokenWindows(order=)")
        if int(self.n) < 1:
            raise ValueError(f"TokenWindows({self.n}): a positive number of tokens")
        if self.packing is not None and self.order is DocumentOrder.SHUFFLED:
            raise ValueError(
                "TokenWindows: packing and DocumentOrder.SHUFFLED together: "
                "packing orders the documents"
            )


#: What `Plan(units=)` takes.
Unit: TypeAlias = "Rows | Clips | Spans | Patches | TokenWindows"


class BucketMetric(Enum):
    """How a sample's nearest bucket is chosen, for `Buckets(metric=)`."""

    LOG_ASPECT = "log_aspect"
    """The bucket whose aspect ratio is nearest on a log scale (equally far wider and narrower), the
    first of equals."""
    ASPECT = "aspect"
    """The bucket whose width over height is nearest, the narrower of equals (musubi-tuner's
    `BucketSelector`)."""


@dataclass(frozen=True)
class Buckets:
    """Batch samples of similar shape or length together, each batch one bucket.

    ```python
    # Images: each batch one of three shapes, by the nearest aspect ratio.
    sizes = [(256, 256), (192, 320), (320, 192)]
    forebay.Plan(ds, global_batch_size=32, batching=forebay.Buckets(sizes=sizes))
    # Audio: whole clips grouped by duration.
    forebay.Plan(ds, global_batch_size=32, units=forebay.Spans(max_seconds=20.0),
                 batching=forebay.Buckets(seconds=[5, 10, 20]))
    # Images and videos (Wan): each key (frames, height, width) its own batch size per rank.
    forebay.Plan(ds, global_batch_size=8, units=forebay.Clips(frames=(81, 49, 33, 17), fps=16),
                 batching=forebay.Buckets(sizes=[(480, 832), (832, 480)],
                                          batch={(81, 480, 832): 1, (1, 480, 832): 8, ...}))
    ```

    Start the transform chain with `forebay.Resize(None, fit=...)` to choose how a sample fits its
    bucket's size.

    Args:
        sizes: The `(height, width)` shapes, or `(frames, height, width)` for clips of several
            lengths. Each sample takes the one nearest its aspect ratio (`metric=`), unless `of`
            assigns them.
        seconds: Duration bounds for audio: each clip goes to the first bucket at least as long as
            it.
        of: The bucket index of each row, as a sequence or the name of a column that holds it.
        batch: With frame-count tiers (`Clips(frames=(...))`): the batch size per rank of every key
            `(frames, height, width)` a sample can have (an image's frames is 1).
        metric: How the nearest size is chosen.
        column: The image or video column whose stored sizes place each row. `None`: the unit's
            (`Clips(column=)`), or `"image"` for rows.

    Raises:
        ValueError: Neither or both of `sizes` and `seconds` are given, a size has the wrong length,
            or a batch size is below 1."""

    sizes: tuple[tuple[int, ...], ...] | None = None
    _: KW_ONLY
    seconds: tuple[float, ...] | None = None
    of: Sequence[int] | str | None = None
    batch: Mapping[tuple[int, int, int], int] | None = None
    metric: BucketMetric = BucketMetric.LOG_ASPECT
    column: str | None = None

    def __post_init__(self) -> None:
        s = object.__setattr__
        if self.sizes is not None:
            s(self, "sizes", tuple(tuple(int(x) for x in b) for b in self.sizes))
        if self.seconds is not None:
            s(self, "seconds", tuple(float(x) for x in self.seconds))
        if self.of is not None and not isinstance(self.of, str):
            s(self, "of", tuple(int(b) for b in self.of))
        check_option(self.metric, (BucketMetric,), "Buckets(metric=)")
        if (self.sizes is None) == (self.seconds is None):
            raise ValueError("Buckets: give sizes= (images, video) or seconds= (audio)")
        if self.sizes is not None and (
            not self.sizes or any(len(b) not in (2, 3) for b in self.sizes)
        ):
            raise ValueError("Buckets(sizes=): (height, width) or (frames, height, width) shapes")
        if self.batch is not None:
            sizes = self.sizes or ()
            if any(len(b) != 2 for b in sizes):
                raise ValueError(
                    "Buckets(batch=): spatial sizes= only, (height, width); "
                    "the frames come from the unit"
                )
            for key, n in self.batch.items():
                k: tuple[int, ...] = tuple(key)
                if len(k) != 3 or (k[1], k[2]) not in sizes or n < 1:
                    raise ValueError(
                        f"Buckets(batch=): {k!r}: {n!r}: "
                        "keys (frames, height, width) of the sizes, batch sizes of at least 1"
                    )

    @property
    def spatial(self) -> tuple[tuple[int, int], ...]:
        """The `(height, width)` of each size."""
        assert self.sizes is not None
        return tuple((b[-2], b[-1]) for b in self.sizes)


@dataclass(frozen=True)
class Budget:
    """Fill each audio batch up to a number of seconds, instead of a fixed number of clips.

    Clips are grouped by duration (`Buckets(seconds=)` on the same plan, or one group), and each
    batch takes as many clips from one group as fit the budget. Short clips therefore make large
    batches, and long clips make small ones, as with Lhotse's `DynamicBucketingSampler`.

    ```python
    plan = forebay.Plan(ds, global_batch_size=64, units=forebay.Spans(max_seconds=20.0),
                        batching=forebay.Budget(seconds=12, buckets=[2, 4, 6]))
    ```

    The batch size differs between steps and between ranks, and never exceeds
    `Plan.local_batch_size`. Because that limit depends on the number of ranks, a checkpoint resumes
    only on the world size it was saved on. The clips left over at the end of an epoch carry into
    the next one; with `Plan(last=forebay.Last.PARTIAL)` they are delivered as smaller batches
    instead, and a rank with no clips left gets an empty batch.

    Args:
        seconds: The budget of one batch, in seconds of audio.
        buckets: The duration bounds of the groups, as `Buckets(seconds=)`. `None`: one group.
        quadratic: Charge long clips more: with `quadratic=q`, a clip of `d` seconds counts as
            `d + d**2 / q`. This suits models whose cost grows with the square of the length, such
            as attention.
        bucket_seconds: A separate budget for each duration bucket, used instead of `seconds`.
        padded: Count the padding. `True` charges a batch its number of clips times its longest
            clip, as Lhotse's `TimeConstraint` does. `False` charges the sum of the clips'
            durations.

    Raises:
        ValueError: The budget is not positive."""

    seconds: float
    _: KW_ONLY
    buckets: tuple[float, ...] | None = None
    quadratic: float | None = None
    bucket_seconds: tuple[float, ...] | None = None
    padded: bool = True

    def __post_init__(self) -> None:
        if self.buckets is not None:
            object.__setattr__(self, "buckets", tuple(float(b) for b in self.buckets))
        if self.bucket_seconds is not None:
            object.__setattr__(self, "bucket_seconds", tuple(float(b) for b in self.bucket_seconds))
        if not self.seconds > 0:
            raise ValueError(f"Budget(seconds={self.seconds}): a positive budget")


@dataclass(frozen=True)
class RandomSize:
    """Give each step's images one size, drawn at random from a list.

    ```python
    sizes = [(224, 224), (168, 224), (112, 224)]
    plan = forebay.Plan(ds, global_batch_size=64, batching=forebay.RandomSize(sizes))
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(forebay.RandomResizedCrop(None))
    ```

    Every rank draws the same size. [`Buckets`][forebay.Buckets] instead groups images by their own
    shape. A transform takes the step's size when its own is `None`. `batch["bucket"]` is the
    index of the size.

    Args:
        sizes: The `(height, width)` sizes. A size listed twice is drawn twice as often.

    Raises:
        ValueError: There is no size, or one is not a positive `(height, width)`."""

    sizes: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        sizes = tuple(tuple(int(x) for x in s) for s in self.sizes)
        if not sizes or any(len(s) != 2 or min(s) < 1 for s in sizes):
            raise ValueError(f"RandomSize({self.sizes}): (height, width) sizes")
        object.__setattr__(self, "sizes", sizes)


#: What `Plan(batching=)` takes.
Batching: TypeAlias = "Buckets | Budget | RandomSize"

#: Every unit type, for checks.
UNITS = (Rows, RandomRows, Clips, Spans, Patches, TokenWindows)

__all__ = [
    "Rows",
    "RandomRows",
    "Clips",
    "Spans",
    "Patches",
    "Grid",
    "TokenWindows",
    "Tile",
    "ThreeViews",
    "CenterView",
    "RowOffsets",
    "RowAt",
    "Anywhere",
    "Point",
    "Foreground",
    "ByClass",
    "Buckets",
    "BucketMetric",
    "Budget",
    "RandomSize",
    "box_columns",
]
