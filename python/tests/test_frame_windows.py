"""Clips of frame rows: every window of a run (`Tile(frames=, stride=)`, overlapping when the stride is shorter than
the window) and a clip's tensor read at the row another column names (`Tensor(rows=forebay.RowAt(...))`).

The dataset is MPI-Sintel's layout in small: each scene's frames as rows, in a clean and a final pass, the flow of
each consecutive pair stored once, on the clean pass's row of the pair, and `flow_row` naming that row on every row.
Every pair of each scene is one sample, its frames and its flow checked against the arrays written, and the plan
counts them before any source exists."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer

H, W = 12, 16
SCENES = {"alley": 5, "cave": 3}  # (frames per scene)


def _frame(p: int, s: int, i: int) -> np.ndarray:
    return np.full((H, W, 3), 40 * p + 10 * s + i, np.uint8)


def _flow(s: int, i: int) -> np.ndarray:
    return np.full((H, W, 2), 100 * s + i, np.float32)


def _dataset(tmp_path: Path) -> tuple[forebay.Dataset, list[tuple[int, int, int]]]:
    rows: list[tuple[int, int, int]] = []  # (pass, scene, frame) of each row
    clean: dict[tuple[int, int], int] = {}
    for p in (0, 1):  # (clean, final)
        for s, n in enumerate(SCENES.values()):
            for i in range(n):
                if p == 0:
                    clean[(s, i)] = len(rows)
                rows.append((p, s, i))
    path = str(tmp_path / "frames")
    writer.write(
        path,
        {
            "image": writer.Image(),
            "flow": writer.Tensor(forebay.DType.FLOAT32, (H, W, 2)),
            "scene": np.int64,
            "flow_row": np.int64,
        },
        [
            {
                "image": [_frame(*r) for r in rows],
                # (the final pass's rows hold no flow of their own: zeros, never read)
                "flow": [
                    _flow(s, i) if p == 0 else np.zeros((H, W, 2), np.float32) for p, s, i in rows
                ],
                "scene": np.asarray([10 * p + s for p, s, _ in rows], np.int64),
                "flow_row": np.asarray([clean[(s, i)] for _, s, i in rows], np.int64),
            }
        ],
    )
    return forebay.Dataset(path), rows


UNITS = forebay.Clips(frames=2, group="scene", tile=forebay.Tile(frames=2, stride=1))


def test_every_pair_once_with_the_flow_of_its_clean_row(tmp_path: Path) -> None:
    ds, rows = _dataset(tmp_path)
    pairs = 2 * sum(n - 1 for n in SCENES.values())
    plan = forebay.Plan(ds, global_batch_size=2, seed=0, units=UNITS, last=forebay.Last.PARTIAL)
    assert plan.samples(epoch=0) == pairs
    pipe = forebay.Pipeline(
        plan, forebay.Image(), forebay.Tensor("flow", rows=forebay.RowAt("flow_row"))
    ).transform(forebay.Resize((H, W)))
    seen = []
    for _, b in pipe.epoch(0):
        for k in range(len(b["position"])):
            r0, r1 = (int(x) for x in np.asarray(b["row"])[k])
            (p, s, i), nxt = rows[r0], rows[r1]
            assert nxt == (p, s, i + 1)
            np.testing.assert_array_equal(
                np.asarray(b["image"])[k, 0], _frame(p, s, i).transpose(2, 0, 1)
            )
            np.testing.assert_array_equal(
                np.asarray(b["image"])[k, 1], _frame(p, s, i + 1).transpose(2, 0, 1)
            )
            np.testing.assert_array_equal(np.asarray(b["flow"])[k], _flow(s, i))
            seen.append((p, s, i))
    assert sorted(seen) == sorted(
        (p, s, i) for p in (0, 1) for s, n in enumerate(SCENES.values()) for i in range(n - 1)
    )


def test_windows_longer_than_the_clip_and_their_tails(tmp_path: Path) -> None:
    ds, _ = _dataset(tmp_path)
    # (alley's 5 frames: windows of 3 every 2 rows start at 0 and 2; cave's 3 frames are one window; each pass)
    plan = forebay.Plan(
        ds,
        global_batch_size=2,
        units=forebay.Clips(frames=2, group="scene", tile=forebay.Tile(frames=3, stride=2)),
    )
    assert plan.samples(epoch=0) == 2 * (2 + 1)
    # (back to back, a remainder of half a window gets one ending at the run's end: alley's 5 frames give windows at
    # 0, 2 and 3, cave's 3 frames at 0 and 1)
    plan = forebay.Plan(
        ds,
        global_batch_size=2,
        units=forebay.Clips(frames=2, group="scene", tile=forebay.Tile(frames=2)),
    )
    assert plan.samples(epoch=0) == 2 * (3 + 2)


def test_refusals(tmp_path: Path) -> None:
    ds, _ = _dataset(tmp_path)
    with pytest.raises(ValueError, match="frame rows' \\(Clips\\(group=\\)\\) in frames"):
        forebay.Clips(frames=2, group="scene", tile=forebay.Tile(2.0))
    with pytest.raises(ValueError, match="a video's windows are in seconds"):
        forebay.Clips(frames=2, tile=forebay.Tile(frames=2))
    with pytest.raises(ValueError, match="give seconds= .* or frames="):
        forebay.Tile()
    with pytest.raises(ValueError, match="RowAt"):
        forebay.Pipeline(
            forebay.Plan(ds, global_batch_size=2),
            forebay.Tensor("flow", rows=forebay.RowAt("flow_row")),
        )
    with pytest.raises(ValueError, match="no such column"):
        forebay.Pipeline(
            forebay.Plan(ds, global_batch_size=2, units=UNITS),
            forebay.Image(),
            forebay.Tensor("flow", rows=forebay.RowAt("pair_row")),
        )
