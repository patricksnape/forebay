"""Exact per-epoch counts from the plan alone (`Plan.steps(epoch)`, `Plan.samples(epoch)`): budgets, window plans and
partial ends vary them from epoch to epoch, and each count equals what the epoch delivers, every rank's real samples
summed."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

#: The audio budget probe's clip durations, in seconds, in row order.
SECONDS = [0.10, 0.10, 0.10, 0.25] * 3


@pytest.fixture(scope="module")
def audio(tmp_path_factory: pytest.TempPathFactory) -> str:
    d = tmp_path_factory.mktemp("counts-audio")
    paths = []
    for i, s in enumerate(SECONDS):
        n = round(8000 * s)
        x = (3000 * np.sin(2 * np.pi * 100 * (i + 1) * np.arange(n) / 8000)).astype("<i2")
        with wave.open(str(d / f"{i:02d}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(x.tobytes())
        paths.append(str(d / f"{i:02d}.wav"))
    forebay.index.table(
        str(d / "ds"),
        {"audio": paths, "duration": SECONDS, "label": list(range(12))},
        file_columns={"audio": forebay.index.File()},
    )
    return str(d / "ds")


@pytest.fixture(scope="module")
def images(tmp_path_factory: pytest.TempPathFactory) -> str:
    d = tmp_path_factory.mktemp("counts-images")
    paths = []
    for i in range(30):
        Image.new("RGB", (8, 8), (i, i, i)).save(d / f"{i}.png")
        paths.append(str(d / f"{i}.png"))
    forebay.index.table(
        str(d / "ds"),
        {"image": paths, "label": [i % 3 for i in range(30)]},
        file_columns={"image": forebay.index.File()},
    )
    return str(d / "ds")


def _budget(ds: str, world: int, rank: int) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(ds),
        global_batch_size=12,
        seed=1,
        world_size=world,
        rank=rank,
        last=forebay.Last.PARTIAL,
        units=forebay.Spans(max_seconds=0.25),
        batching=forebay.Budget(seconds=0.5),
    )
    return forebay.Pipeline(plan, forebay.Audio(rate=8000)).to_numpy()


def _delivered(pipe: forebay.Pipeline, e: int) -> int:
    return sum(len(np.asarray(b["row"])) for _, b in pipe.epoch(e))


def test_an_audio_budget_counts_each_epoch(audio: str) -> None:
    """12 clips under a 0.5 s budget: 5, 5, 6 and 4 steps on one rank, 3, 3, 3 and 2 on two, and 12 samples every
    epoch however the ranks split them (a filler batch is not a sample)."""
    one = _budget(audio, 1, 0)
    assert [one.plan.steps(e) for e in range(4)] == [5, 5, 6, 4]
    two = [_budget(audio, 2, r) for r in range(2)]
    assert (
        [two[0].plan.steps(e) for e in range(4)]
        == [two[1].plan.steps(e) for e in range(4)]
        == [3, 3, 3, 2]
    )
    for e in range(4):
        assert one.plan.samples(e) == two[0].plan.samples(e) == two[1].plan.samples(e) == 12
        assert _delivered(one, e) == 12
        assert sum(_delivered(p, e) for p in two) == 12


@pytest.mark.parametrize("last", [forebay.Last.WRAP, forebay.Last.PARTIAL, forebay.Last.DROP])
def test_partial_and_dropped_ends(images: str, last: forebay.Last) -> None:
    """30 images in batches of 8: the epoch's own 30 samples (24 when the last batch is dropped)."""
    plan = forebay.Plan(forebay.Dataset(images), global_batch_size=8, seed=0, last=last)
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((8, 8))).to_numpy()
    want = 24 if last is forebay.Last.DROP else 30
    for e in range(2):
        assert pipe.plan.samples(e) == want
        if (
            last is not forebay.Last.WRAP
        ):  # (a wrapped epoch's last step carries the next epoch's first samples)
            assert _delivered(pipe, e) == want


def test_weights_and_window_plans_vary_by_epoch(images: str) -> None:
    """Fractional weights and a window plan: each epoch's count is what it delivers."""
    w = np.where(np.arange(30) % 3 == 0, 1.5, 0.75)
    plan = forebay.Plan(
        forebay.Dataset(images),
        global_batch_size=4,
        seed=2,
        weights=w,
        last=forebay.Last.PARTIAL,
        window=forebay.StorageWindow(reuse=2, pool_mb=1, block_mb=1),
    )
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((8, 8))).to_numpy()
    for e in range(3):
        assert pipe.plan.samples(e) == _delivered(pipe, e), e
        assert pipe.plan.steps(e) == len(list(pipe.epoch(e)))
