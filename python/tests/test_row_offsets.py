"""`forebay.RowOffsets` (`forebay.Fields(rows=)`): a dataset column read at each sample's neighbour rows, in logical episode order.

The reference is LeRobot's `delta_timestamps` for non-video keys (lerobot `datasets/utils.delta_window` and the
dataset reader's query indices), written out per sample here: in the episode-sorted table, the rows `idx + delta`
clamped to the episode's rows `[from, to)`, with `is_pad` where the clamp moved a row. A dataset stored in another
row order (as a priming that permutes rows leaves it) is read in the logical order of its `order=` column, and
refused without one."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay.keys import is_pad_of

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)

#: Episode lengths (frames), and the deltas of diffusion policy on pusht (state: -1, 0; action: -1 .. 14).
LENGTHS = (5, 1, 9, 3, 12)
STATE, ACTION = (-1, 0), tuple(range(-1, 15))


def _table() -> dict[str, np.ndarray]:
    """The episode-sorted table: per frame its episode, frame index, state (2) and action (2)."""
    ep = np.concatenate([np.full(n, e) for e, n in enumerate(LENGTHS)]).astype(np.int64)
    fi = np.concatenate([np.arange(n) for n in LENGTHS]).astype(np.int64)
    k = np.arange(len(ep), dtype=np.float32)
    return {
        "episode": ep,
        "frame_index": fi,
        "state": np.stack([k, -k], 1),
        "action": np.stack([k + 0.5, 100 + k], 1),
    }


def _lerobot(
    t: dict[str, np.ndarray], idx: int, deltas: tuple[int, ...]
) -> tuple[list[int], list[bool]]:
    """LeRobot's query rows and is_pad for frame `idx` of the sorted table (per sample, plain Python)."""
    e = int(t["episode"][idx])
    rows_of = [i for i in range(len(t["episode"])) if int(t["episode"][i]) == e]
    start, end = rows_of[0], rows_of[-1] + 1
    rows, pad = [], []
    for d in deltas:
        q = idx + d
        pad.append(q < start or q >= end)
        rows.append(min(max(q, start), end - 1))
    return rows, pad


def _write(path: str, perm: np.ndarray) -> str:
    t = _table()
    writer.write(
        path,
        {
            "episode": np.int64,
            "frame_index": np.int64,
            "state": writer.List(np.float32),
            "action": writer.List(np.float32),
        },
        [
            {
                "episode": t["episode"][perm].tolist(),
                "frame_index": t["frame_index"][perm].tolist(),
                "state": [x.tolist() for x in t["state"][perm]],
                "action": [x.tolist() for x in t["action"][perm]],
            }
        ],
    )
    return path


def _pipe(ds: forebay.Dataset, order: str | None, device: str) -> forebay.Pipeline:
    p = forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=4, seed=0, last=forebay.Last.PARTIAL),
        forebay.Fields("episode", "frame_index"),
        *(
            forebay.Fields(col, rows=forebay.RowOffsets(deltas, group="episode", order=order))
            for col, deltas in (("state", STATE), ("action", ACTION))
        ),
    )
    return p.to_numpy() if device == "cpu" else p.to_torch("cuda:0")


def _host(x: object) -> np.ndarray:
    return np.asarray(x.cpu() if hasattr(x, "cpu") else x)  # type: ignore[attr-defined]


def _check(p: forebay.Pipeline) -> int:
    """Every sample's neighbour values and pads equal LeRobot's, found by (episode, frame index) in the sorted
    table."""
    t = _table()
    where = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(t["episode"], t["frame_index"]))}
    n = 0
    for _, b in p.epoch(0):
        for i in range(len(b["row"])):
            idx = where[(int(_host(b["episode"])[i]), int(_host(b["frame_index"])[i]))]
            for col, deltas in (("state", STATE), ("action", ACTION)):
                rows, pad = _lerobot(t, idx, deltas)
                np.testing.assert_array_equal(_host(b[col])[i], t[col][rows])
                np.testing.assert_array_equal(_host(b[is_pad_of(col)])[i], pad)
            n += 1
    return n


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_sorted_layout_matches_lerobot(tmp_path: Path, device: str) -> None:
    ds = forebay.Dataset(_write(str(tmp_path / "d"), np.arange(sum(LENGTHS))))
    assert _check(_pipe(ds, None, device)) == sum(LENGTHS)
    assert _check(_pipe(ds, "frame_index", device)) == sum(LENGTHS)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_permuted_layout_reads_logical_order(tmp_path: Path, device: str) -> None:
    """Rows stored in a shuffled order: `order=` restores each episode's frame order; without it the layout is
    refused (its groups are not contiguous)."""
    perm = np.random.default_rng(3).permutation(sum(LENGTHS))
    ds = forebay.Dataset(_write(str(tmp_path / "d"), perm))
    assert _check(_pipe(ds, "frame_index", device)) == sum(LENGTHS)
    with pytest.raises(ValueError, match="not contiguous"):
        forebay.Pipeline(
            forebay.Plan(ds),
            forebay.Fields("state", rows=forebay.RowOffsets(STATE, group="episode")),
        )


def test_refusals(tmp_path: Path) -> None:
    ds = forebay.Dataset(_write(str(tmp_path / "d"), np.arange(sum(LENGTHS))))
    with pytest.raises(ValueError, match="no column 'nope'"):
        forebay.Pipeline(
            forebay.Plan(ds),
            forebay.Fields("nope", rows=forebay.RowOffsets(STATE, group="episode")),
        )
    with pytest.raises(ValueError, match="share an order value"):
        forebay.Pipeline(
            forebay.Plan(ds),
            forebay.Fields(
                "state", rows=forebay.RowOffsets(STATE, group="episode", order="episode")
            ),
        )
    with pytest.raises(ValueError, match="at least one delta"):
        forebay.RowOffsets((), group="episode")
