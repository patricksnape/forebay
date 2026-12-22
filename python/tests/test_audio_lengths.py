"""Audio clips longer than their batch's budget, or than their row's `duration` says."""

from __future__ import annotations

import os
import warnings
import wave
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import _forebay

GPU = os.environ.get("FOREBAY_GPU_TESTS") == "1" and _forebay.HAS_CUDA
DEVICES = ["cpu", *(["cuda:0"] if GPU else [])]
RATE = 16000


def _dataset(d: Path, seconds: list[float], durations: list[float]) -> forebay.Dataset:
    paths = []
    for i, s in enumerate(seconds):
        paths.append(str(d / f"{i}.wav"))
        with wave.open(paths[-1], "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(np.full(int(s * RATE), 1000 * (i + 1), "<i2").tobytes())
    rows = {"audio": paths, "duration": durations}
    files = {"audio": forebay.index.File()}
    return forebay.index.table(str(d / "ds"), rows, file_columns=files).dataset


def _on(pipe: forebay.Pipeline, device: str) -> forebay.Pipeline:
    return pipe.to_numpy() if device == "cpu" else pipe.to_torch(device)


@pytest.mark.parametrize("device", DEVICES)
def test_a_clip_longer_than_the_budget_is_a_step_alone(tmp_path: Path, device: str) -> None:
    seconds = [2.0, 3.0, 25.0, 1.0, 2.5]
    ds = _dataset(tmp_path, seconds, seconds)
    plan = forebay.Plan(
        ds,
        global_batch_size=4,
        seed=0,
        batching=forebay.Budget(seconds=6.0),
        last=forebay.Last.PARTIAL,
    )
    steps = {}
    for step, b in _on(forebay.Pipeline(plan, forebay.Audio(rate=RATE)), device).epoch(0):
        assert int(b["failures"]) == 0
        steps[step] = (np.asarray(b["row"]).tolist(), tuple(b["audio"].shape))
    assert len(steps) == plan.steps(0)
    assert sorted(r for rows, _ in steps.values() for r in rows) == [0, 1, 2, 3, 4]
    long = [(rows, shape) for rows, shape in steps.values() if 2 in rows]
    assert long == [([2], (1, 25 * RATE))]


def test_a_file_longer_than_its_duration_warns_once(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, [5.9, 2.0, 5.9, 2.0], [5, 2, 5, 2])
    # A budget lays its batches out by `duration`.
    plan = forebay.Plan(ds, global_batch_size=2, seed=0, batching=forebay.Budget(seconds=12.0))
    pipe = forebay.Pipeline(plan, forebay.Audio(rate=RATE)).to_numpy()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for _ in pipe.epoch(0):
            pass
    text = [str(w.message) for w in seen if "`duration`" in str(w.message)]
    assert len(text) == 1
    assert "is 5.90 s long" in text[0] and "about 5.00 s" in text[0]
