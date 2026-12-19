"""Joint image and clip batches planned from a dataset's manifest (Wan-style training on images and videos).

Private until the API switch, where they become `Plan(units=forebay.Clips(frames=81),
batching=(forebay.Buckets(sizes=[...]), forebay.Budget(pixels=...)))`. A video row is one clip of the unit's frames;
an image row (a frame count of at most one) is a one-frame clip. Each sample takes the spatial bucket nearest its
aspect ratio, and its planned cost is frames x height x width of that bucket. A rank's batch is one medium and one
bucket, as many samples as its pixel budget allows and at most its share of the global batch; every rank's part of
a step is the same medium. A mixture counts samples (`Mixture(proportion=)` is a share of the epoch's samples), and
[`MediaPlan.shares`][forebay._media.MediaPlan.shares] reports both the sample share and the step share.

The plan is computed natively (`forebay_plan::media`) from the rows' sizes, frame counts and weights: no Python
runs per sample. An epoch is planned whole when first reached; a view of `n` steps then costs `O(n)`."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from forebay._typing import NDArray

from forebay import Dataset, Plan, _forebay
from forebay._working import selection
from forebay.annotations import attributes
from forebay.options import shuffle_of
from forebay.spec import Term, compile_weights


class Medium(IntEnum):
    """What a sample is."""

    IMAGE = 0
    """An image row: a one-frame clip."""
    CLIP = 1
    """A clip of a video row."""


@dataclass(frozen=True)
class Clips:
    """One clip of `frames` frames per video row; an image row is a one-frame clip."""

    frames: int


@dataclass(frozen=True)
class Buckets:
    """The spatial sizes, `(height, width)`, samples are batched at: each takes the one nearest its aspect ratio."""

    sizes: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if not self.sizes or any(len(s) != 2 for s in self.sizes):
            raise ValueError("Buckets(sizes=): spatial sizes only, (height, width); the frames come from the unit")


@dataclass(frozen=True)
class PixelBudget:
    """Each rank's pixels per step: frames x height x width summed over its batch. A sample over it raises."""

    pixels: int


class MediaPlan:
    """The steps of a plan over image and video rows: every rank's batch, slot by slot, from the manifest alone.

    Args:
        plan: The plan: its dataset, seed, shuffle, weights (a `Mixture` counts samples), global batch and ranks.
        units: The clip of a video row.
        batching: The buckets and each rank's pixel budget.
        column: The media column whose sizes the manifest records (`<column>_width`, `<column>_height`).
        frames: The column of each row's frame count (an image's is at most one).

    Raises:
        ValueError: The manifest records no sizes or frame counts, or a sample is over the pixel budget."""

    def __init__(self, plan: Plan, units: Clips, batching: tuple[Buckets, PixelBudget], column: str = "media",
                 frames: str = "frames") -> None:
        buckets, budget = batching
        if not isinstance(plan.source, Dataset):
            raise ValueError("MediaPlan: a forebay.Dataset (its manifest records the sizes)")
        attrs = attributes(plan.source)
        names = _forebay.size_columns(column, list(attrs.keys()))
        if names is None or frames not in attrs:
            raise ValueError(f"MediaPlan: the dataset records no sizes of {column!r} or no {frames!r} column")
        keep = None if plan.rows is None else selection(plan.rows, attrs.rows)
        weights = compile_weights(attrs, plan.where, plan.weights if isinstance(plan.weights, Term) else None,
                                  plan.epoch_size, keep=keep)
        if plan.weights is not None and not isinstance(plan.weights, Term):
            weights = weights * np.asarray(plan.weights, float)
        self.plan = plan
        self.units = units
        self.batching = batching
        self._native = _forebay.MediaPlanner(
            np.ascontiguousarray(attrs[names[1]], np.uint32), np.ascontiguousarray(attrs[names[0]], np.uint32),
            np.ascontiguousarray(attrs[frames], np.uint32), np.ascontiguousarray(weights, np.float64),
            units.frames, [(int(h), int(w)) for h, w in buckets.sizes], int(budget.pixels), plan.global_batch_size,
            world=plan.world_size, seed=plan.seed, shuffle=shuffle_of(plan.shuffle).value)

    def steps(self, epoch: int = 0) -> int:
        """The steps of training epoch `epoch` (they vary from epoch to epoch)."""
        return int(self._native.epoch_steps(epoch))

    def samples(self, epoch: int = 0) -> int:
        """The samples of training epoch `epoch`, every rank's (each delivered once)."""
        return int(self._native.epoch_samples(epoch))

    def epoch_bounds(self, epoch: int = 0) -> tuple[int, int]:
        """The first step of `epoch` and the first after it."""
        return int(self._native.epoch_first_step(epoch)), int(self._native.epoch_first_step(epoch + 1))

    def view(self, steps: int = 200, start: int = 0) -> dict[str, NDArray]:
        """Every slot of every rank in global steps `[start, start + steps)`.

        Columns: `step`, `epoch`, `rank`, `slot`, `medium` (a [`Medium`][forebay._media.Medium] value), `bucket`,
        `height`, `width`, `frames`, `cost` (frames x height x width), `row`, `position` (the sample's use),
        `draw` (its draw key: the seed and the use, never the rank or step), `real` and `weight` (one over the
        step's real samples, 0 for a filler slot)."""
        cols = self._native.tables(steps, start)
        out: dict[str, NDArray] = {k: np.asarray(v, np.int64) for k, v in cols.items()
                                   if k not in ("real", "weight", "draw")}
        out["draw"] = np.asarray(cols["draw"], np.uint64)
        out["real"] = np.asarray(cols["real"], bool)
        out["weight"] = np.asarray(cols["weight"], np.float64)
        return out

    def shares(self, epoch: int = 0) -> dict[Medium, tuple[float, float]]:
        """Each medium's share of the epoch's samples and of its steps.

        A mixture counts samples, and a medium of smaller batches takes a larger share of the steps."""
        a, b = self.epoch_bounds(epoch)
        v = self.view(b - a, a)
        first = v["slot"] == 0
        step_medium = v["medium"][first & (v["rank"] == 0)]
        real = v["medium"][v["real"]]
        return {m: (float((real == m).mean()), float((step_medium == m).mean())) for m in Medium}
