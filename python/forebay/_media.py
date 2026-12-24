"""Joint image and clip batches planned from a dataset's manifest (Wan-style training on both).

```python
Plan(
    units=forebay.Clips(frames=(81, 49, 33, 17)),
    batching=forebay.Buckets(sizes=[...], batch={...}),
)
```

A video row is one clip of the longest frame-count tier its frames hold at the clip's spacing (a
video shorter than every tier is not used); an image row (a frame count of at most one) is a
one-frame clip. Each sample takes the spatial bucket nearest its aspect ratio, so its key is
`(frames, height, width)`, and a rank's batch is one key, of that key's batch size in the table.
Every rank's part of a step is the same medium. A mixture counts samples (`Mixture(proportion=)` is
a share of the epoch's samples), and [`MediaPlan.shares`][forebay._media.MediaPlan.shares] reports
both the sample share and the step share.

An epoch's end follows `Plan(last=)`: `Last.WRAP` carries each key's leftover samples into the next
epoch (no fillers), `Last.PARTIAL` completes the last batches with fillers (weight 0), and
`Last.DROP` drops them. Each real sample of a step weighs one over the step's real samples.

The plan is computed natively (`forebay_plan::media`) from the rows' sizes, frame counts and
weights: no Python runs per sample. [`pipeline`][forebay._media.pipeline] drives the image engine
with the plan's image steps and the video engine with its clip steps, or the tensor engine with
every step: rows of cached tensors (Wan latents `[16, F', H', W']`), each step's tensors of its
key's shape ([`Tensor`][forebay._media.Tensor])."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np
from forebay._typing import NDArray

from forebay import Dataset, Plan, _forebay
from forebay.units import Buckets, Clips
from forebay._working import selection
from forebay.annotations import attributes
from forebay.options import Decompress, DType, dtype_of, shuffle_of
from forebay.spec import Term, compile_weights

if TYPE_CHECKING:
    from forebay import Pipeline


class Medium(IntEnum):
    """What a sample is."""

    IMAGE = 0
    """An image row: a one-frame clip."""
    CLIP = 1
    """A clip of a video row."""


class MediaKey(StrEnum):
    """The keys a media plan's pipeline adds to every batch (`pipeline`)."""

    MEDIUM = "medium"
    """The step's [`Medium`][forebay._media.Medium] (an int)."""
    FRAMES = "frames"
    """The batch's frames per sample (1: images)."""
    REAL = "real"
    """Each slot that is not a filler (bool)."""
    WEIGHT = "weight"
    """Each slot's loss weight (float64).

    One over the step's real samples over every rank, 0 for a filler."""


@dataclass(frozen=True)
class Tensor:
    """A tensor column a media plan's steps read, its shape fixed within a key.

    Its item shape may vary on several axes from key to key (Wan latents `[16, F', H', W']`, by the
    sample's frames and size).

    Args:
        column: The column, which is also its key in the batch.
        dtype: The type its items are stored in.
        shape: The shape of one item, `None` on each axis that varies.
        sizes: Per `None` axis of `shape`, in order, the column holding each row's length on that
            axis. Every row of one key must have the same lengths (checked when the pipeline is
            made).
        ragged: Whether items have up to `shape[0]` rows (padded with zeros;
            `batch[column + "_len"]` holds their lengths). A ragged column's shape does not vary.
        decompress: Where to decompress a column stored with `Codec.FBZC`.

    Raises:
        ValueError: `sizes` does not name one column per `None` axis, an axis is below 1, or a
            ragged shape varies."""

    column: str
    dtype: DType
    shape: tuple[int | None, ...]
    sizes: tuple[str, ...] = ()
    ragged: bool = False
    decompress: Decompress = Decompress.AUTO

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", dtype_of(self.dtype, "_media.Tensor(dtype=)"))
        object.__setattr__(
            self, "decompress", Decompress.of(self.decompress, "_media.Tensor(decompress=)")
        )
        shape = tuple(None if d is None else int(d) for d in self.shape)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "sizes", tuple(self.sizes))
        varying = sum(d is None for d in shape)
        if len(self.sizes) != varying or any(d is not None and d < 1 for d in shape) or not shape:
            raise ValueError(
                f"_media.Tensor({self.column!r}): shape {shape} with sizes {self.sizes}: "
                "one sizing column per None axis, the other axes at least 1"
            )
        if self.ragged and varying:
            raise ValueError(
                f"_media.Tensor({self.column!r}): a ragged column's shape does not vary"
            )


class MediaPlan:
    """The steps of a plan over image and video rows, from the manifest alone.

    It holds every rank's batch, slot by slot.

    Args:
        plan: The plan: its dataset, seed, shuffle, weights (a `Mixture` counts samples), ranks,
            draws and `last`. Its global batch sets the stream's shuffle blocks only: the table
            sizes the batches.
        units: The clips of video rows: their frame-count tiers and spacing (`stride` or `fps`).
        batching: The buckets and each key's batch size per rank.
        size_column: The media column whose sizes the manifest records (`width` / `height`, or
            `<column>_width` / `_height`).
        frames: The column of each row's frame count (an image's is at most one).
        fps: The column of each video's frame rate (read with `Clips(fps=)`).

    Raises:
        ValueError: The manifest records no sizes or frame counts, or a used key has no batch
            size."""

    def __init__(
        self,
        plan: Plan,
        units: Clips,
        batching: Buckets,
        size_column: str = "media",
        frames: str = "frames",
        fps: str = "fps",
    ) -> None:
        if not isinstance(plan.dataset, Dataset):
            raise ValueError("MediaPlan: a forebay.Dataset (its manifest records the sizes)")
        attrs = attributes(plan.dataset)
        names = _forebay.size_columns(size_column, list(attrs.keys()))
        if names is None or frames not in attrs:
            raise ValueError(
                f"MediaPlan: the dataset records no sizes of {size_column!r} "
                f"or no {frames!r} column"
            )
        if units.fps is not None and fps not in attrs:
            raise ValueError(
                f"MediaPlan: Clips(fps=) needs each video's frame rate (column {fps!r})"
            )
        keep = None if plan.rows is None else selection(plan.rows, attrs.rows)
        weights = compile_weights(
            attrs,
            plan.where,
            plan.weights if isinstance(plan.weights, Term) else None,
            plan.epoch_size,
            keep=keep,
        )
        if plan.weights is not None and not isinstance(plan.weights, Term):
            weights = weights * np.asarray(plan.weights, float)
        stored = np.asarray(attrs[frames], np.int64)
        held = units.frames_held(stored, attrs[fps] if fps in attrs else np.ones(len(stored)))
        # An image row is one frame.
        held = np.where(stored <= 1, stored.clip(0, 1), held)
        sizes = [(int(h), int(w)) for h, w in batching.spatial]
        assert batching.batch is not None
        table = [(f, sizes.index((h, w)), n) for (f, h, w), n in batching.batch.items()]
        self.plan = plan
        self.units = units
        self.batching = batching
        self._heights = np.ascontiguousarray(attrs[names[1]], np.uint32)
        self._widths = np.ascontiguousarray(attrs[names[0]], np.uint32)
        assigned = self._assigned(attrs, names, batching)
        self._native = _forebay.MediaPlanner(
            self._heights,
            self._widths,
            np.ascontiguousarray(held, np.uint32),
            np.ascontiguousarray(weights, np.float64),
            list(units.tiers),
            sizes,
            table,
            plan.global_batch_size,
            world=plan.world_size,
            seed=plan.seed,
            shuffle=shuffle_of(plan.shuffle).value,
            draws=plan.draws.value,
            last=plan._last.value,
            **({} if assigned is None else {"assigned": assigned}),
        )

    @staticmethod
    def _assigned(attrs: Any, names: Sequence[str], batching: Buckets) -> list[int] | None:
        """Each row's bucket when `Buckets` assigns them, else None.

        `Buckets` assigns them with `of=`, or with a metric the planner lacks."""
        from forebay._bind import nearest
        from forebay.units import BucketMetric

        if isinstance(batching.of, str):
            return [int(b) for b in np.asarray(attrs[batching.of], np.int64)]
        if batching.of is not None:
            return [int(b) for b in batching.of]
        if batching.metric is BucketMetric.LOG_ASPECT:
            return None
        return [
            int(b)
            for b in nearest(attrs[names[0]], attrs[names[1]], batching.spatial, batching.metric)
        ]

    def steps(self, epoch: int = 0) -> int:
        """The steps of training epoch `epoch` (they vary from epoch to epoch)."""
        return int(self._native.epoch_steps(epoch))

    def samples(self, epoch: int = 0) -> int:
        """The samples of training epoch `epoch`, every rank's.

        Its own samples: under `Last.WRAP` some are delivered in the next epoch's steps; under
        `Last.DROP` only the ones its steps deliver."""
        return int(self._native.epoch_samples(epoch))

    def epoch_bounds(self, epoch: int = 0) -> tuple[int, int]:
        """The first step of `epoch` and the first after it."""
        return int(self._native.epoch_first_step(epoch)), int(
            self._native.epoch_first_step(epoch + 1)
        )

    def keys(self) -> list[tuple[int, int, int]]:
        """Each row's key `(frames, height, width)`; `(0, 0, 0)` for a row never used."""
        f, b = self._native.keys()
        sizes = self.batching.spatial
        return [(int(x), *sizes[int(k)]) if x else (0, 0, 0) for x, k in zip(f, b)]

    def view(self, steps: int = 200, start: int = 0) -> dict[str, NDArray]:
        """Every slot of every rank in global steps `[start, start + steps)`.

        Columns: `step`, `epoch` (the step's), `sample_epoch` (the sample's own: under `Last.WRAP` a
        carried sample is the epoch before's), `rank`, `slot`, `medium` (a
        [`Medium`][forebay._media.Medium] value), `bucket`, `height`, `width`, `frames` (the key's),
        `cost` (frames x height x width), `row`, `position` (the sample's use), `draw` (its draw
        key: the seed and the use, never the rank or step), `real` and `weight` (one over the step's
        real samples, 0 for a filler slot)."""
        cols = self._native.tables(steps, start)
        out: dict[str, NDArray] = {
            k: np.asarray(v, np.int64)
            for k, v in cols.items()
            if k not in ("real", "weight", "draw")
        }
        out["draw"] = np.asarray(cols["draw"], np.uint64)
        out["real"] = np.asarray(cols["real"], bool)
        out["weight"] = np.asarray(cols["weight"], np.float64)
        return out

    def shares(self, epoch: int = 0) -> dict[Medium, tuple[float, float]]:
        """Each medium's share of the epoch's real samples and of its steps.

        A mixture counts samples, and a medium of smaller batches takes a larger share of the
        steps."""
        a, b = self.epoch_bounds(epoch)
        v = self.view(b - a, a)
        first = v["slot"] == 0
        step_medium = v["medium"][first & (v["rank"] == 0)]
        real = v["medium"][v["real"]]
        return {m: (float((real == m).mean()), float((step_medium == m).mean())) for m in Medium}

    def cover_boxes(self) -> list[tuple[float, float, float, float]]:
        """Per row: the centre box of its frame with its bucket's aspect ratio.

        The box is `(x0, y0, x1, y1)` in source pixels. Resizing that box to the bucket's size
        covers the bucket and crops the rest evenly (musubi-tuner's resize then centre crop)."""
        out = []
        for (f, bh, bw), h, w in zip(self.keys(), self._heights.tolist(), self._widths.tolist()):
            if not f or not h or not w:
                out.append((0.0, 0.0, float(w), float(h)))
                continue
            # The scale that covers the bucket.
            s = max(bw / w, bh / h)
            cw, ch = bw / s, bh / s
            x0, y0 = (w - cw) / 2, (h - ch) / 2
            out.append((x0, y0, x0 + cw, y0 + ch))
        return out


def pipeline(
    mp: MediaPlan,
    image: str | None = None,
    video: str | None = None,
    tensors: Sequence[Tensor] = (),
) -> Pipeline:
    """A pipeline that delivers a media plan's steps, each at its key's size and batch size.

    Pixels: its image steps come from the image engine and its clip steps from the video engine,
    each sample resized to cover its key's size and centre cropped. Each step's batch holds `video`
    (`[B, frames, 3, H, W]` uint8; an image step's frames is 1).

    Cached tensors: the tensor engine reads every step, each tensor at its key's shape
    (`[B, *shape]`, the `None` axes the key's lengths).

    Every batch also holds `medium` (a [`Medium`][forebay._media.Medium]), `frames`, `row`,
    `position`, `epoch` (each sample's own), `real` and `weight` (one over the step's real samples
    over every rank, 0 for a filler).

    Args:
        mp: The media plan.
        image: The column of the image rows' images.
        video: The column of the video rows' videos.
        tensors: The tensor columns of every row (read alone: not beside `image` or `video`).

    Raises:
        ValueError: The pipeline reads tensors beside pixels, nothing, or not a medium the plan has;
            or a key's rows have tensors of different shapes."""
    import forebay
    from forebay import _Image, _Video
    from forebay.options import Crop

    used = mp._native.used_keys()
    media = {Medium.IMAGE if f <= 1 else Medium.CLIP for f, _, _ in used}
    if tensors:
        if image is not None or video is not None:
            raise ValueError(
                "_media.pipeline: a media plan's tensor columns are read alone, "
                "not beside image or video"
            )
        shapes = _shapes(mp, tensors)
        largest = [
            tuple(max(s[i][d] for s in shapes) for d in range(len(t.shape)))
            for i, t in enumerate(tensors)
        ]
        entries = tuple(
            (t.column, t.dtype, list(sh), t.ragged, t.decompress) for t, sh in zip(tensors, largest)
        )
        return replace(
            forebay.Pipeline(mp.plan), _tensors=entries, _media=mp, _shapes=tuple(shapes)
        )
    missing = [
        m.name.lower()
        for m, col in ((Medium.IMAGE, image), (Medium.CLIP, video))
        if m in media and col is None
    ]
    if missing:
        raise ValueError(
            f"_media.pipeline: the plan has {' and '.join(missing)} rows: name their column"
        )
    u = mp.units
    sizes = mp.batching.spatial
    im = (
        None
        if image is None
        else _Image(
            size=sizes[0],
            crop=Crop.COVER,
            flip=False,
            column=image,
            sized=True,
            sized_by="the media plan",
        )
    )
    vd = (
        None
        if video is None
        else _Video(
            frames=u.tiers[0],
            stride=u.stride,
            fps=u.fps,
            size=sizes[0],
            crop=[tuple(map(float, b)) for b in mp.cover_boxes()],
            sized=True,
            column=video,
        )
    )
    return replace(forebay.Pipeline(mp.plan), _image=im, _video=vd, _media=mp)


def _shapes(mp: MediaPlan, tensors: Sequence[Tensor]) -> list[tuple[tuple[int, ...], ...]]:
    """Per used key of the plan (key order), each tensor's item shape.

    Its `None` axes are the lengths every row of the key has in its sizing columns.

    Raises:
        ValueError: A sizing column is missing, or two rows of one key have different lengths (the
            bucket key must fix the shape)."""
    attrs = attributes(mp.plan.dataset)
    frames, buckets = (np.asarray(x, np.int64) for x in mp._native.keys())
    used = mp._native.used_keys()
    index = {(int(f), int(b)): i for i, (f, b, _) in enumerate(used)}
    of_row = np.array(
        [index.get((int(f), int(b)), -1) if f else -1 for f, b in zip(frames, buckets)], np.int64
    )
    rows = np.flatnonzero(of_row >= 0)
    out: list[list[tuple[int, ...]]] = [[] for _ in used]
    for t in tensors:
        absent = [c for c in t.sizes if c not in attrs]
        if absent:
            raise ValueError(f"_media.Tensor({t.column!r}): no column {absent[0]!r} sizes its axes")
        lengths = (
            np.stack([np.asarray(attrs[c], np.int64)[rows] for c in t.sizes], 1)
            if t.sizes
            else np.zeros((len(rows), 0), np.int64)
        )
        for i, (f, b, _) in enumerate(used):
            mine = of_row[rows] == i
            got = np.unique(lengths[mine], axis=0)
            if len(got) > 1:
                r = rows[mine]
                a, z = (int(r[np.flatnonzero((lengths[mine] == g).all(1))[0]]) for g in got[:2])
                key = (f, *mp.batching.spatial[b])
                raise ValueError(
                    f"_media.Tensor({t.column!r}): key {key} holds rows of lengths "
                    f"{tuple(got[0].tolist())} (row {a}) and {tuple(got[1].tolist())} (row {z}) "
                    "on its varying axes: the key must fix the shape"
                )
            it = iter(got[0].tolist() if len(got) else [1] * len(t.sizes))
            shape = tuple(int(next(it)) if d is None else d for d in t.shape)
            if min(shape, default=1) < 1:
                raise ValueError(
                    f"_media.Tensor({t.column!r}): key {(f, *mp.batching.spatial[b])} "
                    f"has shape {shape}"
                )
            out[i].append(shape)
    return [tuple(s) for s in out]


__all__ = ["Medium", "MediaKey", "Tensor", "MediaPlan", "pipeline"]
