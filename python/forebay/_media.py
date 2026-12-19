"""Joint image and clip batches planned from a dataset's manifest (Wan-style training on images and videos).

Private until the API switch, where they become `Plan(units=forebay.Clips(frames=(81, 49, 33, 17)),
batching=forebay.Buckets(sizes=[...], batch={...}))`. A video row is one clip of the longest frame-count tier its
frames hold at the clip's spacing (a video shorter than every tier is not used); an image row (a frame count of at
most one) is a one-frame clip. Each sample takes the spatial bucket nearest its aspect ratio, so its key is
`(frames, height, width)`, and a rank's batch is one key, of that key's batch size in the table. Every rank's part
of a step is the same medium. A mixture counts samples (`Mixture(proportion=)` is a share of the epoch's samples),
and [`MediaPlan.shares`][forebay._media.MediaPlan.shares] reports both the sample share and the step share.

An epoch's end follows `Plan(last=)`: `Last.WRAP` carries each key's leftover samples into the next epoch (no
fillers), `Last.PARTIAL` completes the last batches with fillers (weight 0), and `Last.DROP` drops them. Each real
sample of a step weighs one over the step's real samples.

The plan is computed natively (`forebay_plan::media`) from the rows' sizes, frame counts and weights: no Python
runs per sample. [`pipeline`][forebay._media.pipeline] drives the image engine with the plan's image steps and the
video engine with its clip steps."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING

import numpy as np
from forebay._typing import NDArray

from forebay import Dataset, Plan, _forebay
from forebay._units import Clips
from forebay._working import selection
from forebay.annotations import attributes
from forebay.options import shuffle_of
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
    """Each slot's loss weight: one over the step's real samples over every rank, 0 for a filler (float64)."""


@dataclass(frozen=True)
class Buckets:
    """The spatial sizes, `(height, width)`, samples are batched at, and each key's batch size per rank.

    Each sample takes the size nearest its aspect ratio. `batch` maps every key `(frames, height, width)` a sample
    can have (images: frames 1) to its batch size per rank.

    Raises:
        ValueError: A size is not `(height, width)`, a batch size is below 1, or a key names another size."""

    sizes: tuple[tuple[int, int], ...]
    batch: Mapping[tuple[int, int, int], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.sizes or any(len(s) != 2 for s in self.sizes):
            raise ValueError("Buckets(sizes=): spatial sizes only, (height, width); the frames come from the unit")
        for k, n in self.batch.items():
            if (k[1], k[2]) not in self.sizes or n < 1:
                raise ValueError(f"Buckets(batch=): {k!r}: {n!r}: keys (frames, height, width) of the sizes, "
                                 "batch sizes of at least 1")


class MediaPlan:
    """The steps of a plan over image and video rows: every rank's batch, slot by slot, from the manifest alone.

    Args:
        plan: The plan: its dataset, seed, shuffle, weights (a `Mixture` counts samples), ranks, draws and `last`.
            Its global batch sets the stream's shuffle blocks only: the table sizes the batches.
        units: The clips of video rows: their frame-count tiers and spacing (`stride` or `fps`).
        batching: The buckets and each key's batch size per rank.
        size_column: The media column whose sizes the manifest records (`width` / `height`, or
            `<column>_width` / `_height`).
        frames: The column of each row's frame count (an image's is at most one).
        fps: The column of each video's frame rate (read with `Clips(fps=)`).

    Raises:
        ValueError: The manifest records no sizes or frame counts, or a used key has no batch size."""

    def __init__(self, plan: Plan, units: Clips, batching: Buckets, size_column: str = "media",
                 frames: str = "frames", fps: str = "fps") -> None:
        if not isinstance(plan.source, Dataset):
            raise ValueError("MediaPlan: a forebay.Dataset (its manifest records the sizes)")
        attrs = attributes(plan.source)
        names = _forebay.size_columns(size_column, list(attrs.keys()))
        if names is None or frames not in attrs:
            raise ValueError(f"MediaPlan: the dataset records no sizes of {size_column!r} or no {frames!r} column")
        if units.fps is not None and fps not in attrs:
            raise ValueError(f"MediaPlan: Clips(fps=) needs each video's frame rate (column {fps!r})")
        keep = None if plan.rows is None else selection(plan.rows, attrs.rows)
        weights = compile_weights(attrs, plan.where, plan.weights if isinstance(plan.weights, Term) else None,
                                  plan.epoch_size, keep=keep)
        if plan.weights is not None and not isinstance(plan.weights, Term):
            weights = weights * np.asarray(plan.weights, float)
        stored = np.asarray(attrs[frames], np.int64)
        held = units.frames_held(stored, attrs[fps] if fps in attrs else np.ones(len(stored)))
        held = np.where(stored <= 1, stored.clip(0, 1), held)  # (an image row: one frame)
        sizes = [(int(h), int(w)) for h, w in batching.sizes]
        table = [(f, sizes.index((h, w)), n) for (f, h, w), n in batching.batch.items()]
        self.plan = plan
        self.units = units
        self.batching = batching
        self._heights = np.ascontiguousarray(attrs[names[1]], np.uint32)
        self._widths = np.ascontiguousarray(attrs[names[0]], np.uint32)
        self._native = _forebay.MediaPlanner(
            self._heights, self._widths, np.ascontiguousarray(held, np.uint32), np.ascontiguousarray(weights, np.float64),
            list(units.tiers), sizes, table, plan.global_batch_size,
            world=plan.world_size, seed=plan.seed, shuffle=shuffle_of(plan.shuffle).value, draws=plan.draws.value,
            last=plan.last.value)

    def steps(self, epoch: int = 0) -> int:
        """The steps of training epoch `epoch` (they vary from epoch to epoch)."""
        return int(self._native.epoch_steps(epoch))

    def samples(self, epoch: int = 0) -> int:
        """The samples of training epoch `epoch`, every rank's.

        Its own samples: under `Last.WRAP` some are delivered in the next epoch's steps; under `Last.DROP` only the
        ones its steps deliver."""
        return int(self._native.epoch_samples(epoch))

    def epoch_bounds(self, epoch: int = 0) -> tuple[int, int]:
        """The first step of `epoch` and the first after it."""
        return int(self._native.epoch_first_step(epoch)), int(self._native.epoch_first_step(epoch + 1))

    def keys(self) -> list[tuple[int, int, int]]:
        """Each row's key `(frames, height, width)`; `(0, 0, 0)` for a row never used."""
        f, b = self._native.keys()
        sizes = self.batching.sizes
        return [(int(x), *sizes[int(k)]) if x else (0, 0, 0) for x, k in zip(f, b)]

    def view(self, steps: int = 200, start: int = 0) -> dict[str, NDArray]:
        """Every slot of every rank in global steps `[start, start + steps)`.

        Columns: `step`, `epoch` (the step's), `sample_epoch` (the sample's own: under `Last.WRAP` a carried sample
        is the epoch before's), `rank`, `slot`, `medium` (a [`Medium`][forebay._media.Medium] value), `bucket`,
        `height`, `width`, `frames` (the key's), `cost` (frames x height x width), `row`, `position` (the sample's
        use), `draw` (its draw key: the seed and the use, never the rank or step), `real` and `weight` (one over
        the step's real samples, 0 for a filler slot)."""
        cols = self._native.tables(steps, start)
        out: dict[str, NDArray] = {k: np.asarray(v, np.int64) for k, v in cols.items()
                                   if k not in ("real", "weight", "draw")}
        out["draw"] = np.asarray(cols["draw"], np.uint64)
        out["real"] = np.asarray(cols["real"], bool)
        out["weight"] = np.asarray(cols["weight"], np.float64)
        return out

    def shares(self, epoch: int = 0) -> dict[Medium, tuple[float, float]]:
        """Each medium's share of the epoch's real samples and of its steps.

        A mixture counts samples, and a medium of smaller batches takes a larger share of the steps."""
        a, b = self.epoch_bounds(epoch)
        v = self.view(b - a, a)
        first = v["slot"] == 0
        step_medium = v["medium"][first & (v["rank"] == 0)]
        real = v["medium"][v["real"]]
        return {m: (float((real == m).mean()), float((step_medium == m).mean())) for m in Medium}

    def cover_boxes(self) -> list[tuple[float, float, float, float]]:
        """Per row: the centre box of its frame with its bucket's aspect ratio, `(x0, y0, x1, y1)` in source pixels.

        Resizing that box to the bucket's size covers the bucket and crops the rest evenly (musubi-tuner's resize
        then centre crop)."""
        out = []
        for (f, bh, bw), h, w in zip(self.keys(), self._heights.tolist(), self._widths.tolist()):
            if not f or not h or not w:
                out.append((0.0, 0.0, float(w), float(h)))
                continue
            s = max(bw / w, bh / h)  # (the scale that covers the bucket)
            cw, ch = bw / s, bh / s
            x0, y0 = (w - cw) / 2, (h - ch) / 2
            out.append((x0, y0, x0 + cw, y0 + ch))
        return out


def pipeline(mp: MediaPlan, image: str = "image", video: str = "video") -> Pipeline:
    """A pipeline that delivers a media plan's steps, each at its key's size and batch size.

    Its image steps come from the image engine and its clip steps from the video engine, each sample resized to
    cover its key's size and centre cropped.

    Each step's batch holds `video` (`[B, frames, 3, H, W]` uint8; an image step's frames is 1), `medium` (a
    [`Medium`][forebay._media.Medium]), `frames`, `row`, `position`, `epoch` (each sample's own), `real` and
    `weight` (one over the step's real samples over every rank, 0 for a filler).

    Args:
        mp: The media plan.
        image: The column of the image rows' images.
        video: The column of the video rows' videos."""
    import forebay
    from forebay import _Image, _Video
    from forebay.options import Crop

    u = mp.units
    sizes = mp.batching.sizes
    im = _Image(size=sizes[0], crop=Crop.COVER, flip=False, column=image, sized=True, sized_by="the media plan")
    vd = _Video(frames=u.tiers[0], stride=None if u.stride == 1 else u.stride, fps=u.fps, size=sizes[0],
                crop=[tuple(map(float, b)) for b in mp.cover_boxes()], sized=True, column=video)
    return replace(forebay.Pipeline(mp.plan), _image=im, _video=vd, _media=mp)


__all__ = ["Medium", "MediaKey", "Buckets", "MediaPlan", "pipeline"]
