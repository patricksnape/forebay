"""`forebay.Clips(at=, clamp=, offsets=)`: one clip per row, anchored at the row's time in a shared
video and kept inside its episode, as LeRobot reads video frames for `delta_timestamps`.

The dataset is LeRobot's layout with one row per frame: every row names the one video holding all
episodes back to back, with its episode and its time in that video. The reference is LeRobot's query
logic written out per sample (lerobot `datasets/utils.delta_window` and the reader's
`_get_query_timestamps`): the rows `idx + round(delta * fps)` clamped to the episode's rows, each
decoded at its own time in the video, padded where the clamp moved it. Every frame of the video
shows its own number as its grey level, so the delivered pixels say which frame each is. The same
clips through lerobot_pusht's hand-built unit table over a one-row index give identical batches, on
the CPU and with NVDEC."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import _units

FPS = 10
LENGTHS = (6, 1, 9, 3, 12)
OFFSETS = (-0.2, -0.1, 0.0, 0.1)
gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
#: How each case decodes and delivers: (decoder, output device).
MODES = {
    "cpu": (forebay.VideoDecode.CPU, None),
    "cpu-to-cuda": (forebay.VideoDecode.CPU, "cuda:0"),
    "nvdec": (forebay.VideoDecode.NVDEC, "cuda:0"),
}
#: Grey levels per frame number (the frame's luma is 16 + 4 * n).
STEP = 4


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> str:
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    n = sum(LENGTHS)
    p = str(tmp_path_factory.mktemp("anchored") / "episodes.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=64x64:r={FPS}:d={n / FPS},format=gray,geq=lum='16+{STEP}*N'",
            "-c:v",
            "libx264",
            "-qp",
            "4",
            "-g",
            "4",
            "-pix_fmt",
            "yuv420p",
            p,
        ],
        check=True,
    )
    return p


def _episodes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frame row: its episode, its time in its episode, and its episode's start in the video."""
    ep = np.concatenate([np.full(n, e) for e, n in enumerate(LENGTHS)]).astype(np.int64)
    ts = np.concatenate([np.arange(n) / FPS for n in LENGTHS])
    from_ts = np.concatenate([np.full(n, sum(LENGTHS[:e]) / FPS) for e, n in enumerate(LENGTHS)])
    return ep, ts, from_ts


def _lerobot(idx: int) -> tuple[list[int], list[bool]]:
    """LeRobot's frames for row `idx`: each delta's clamped row decoded at its time in the video (a
    frame number here), and whether the clamp moved it."""
    ep, ts, from_ts = _episodes()
    rows = [i for i in range(len(ep)) if ep[i] == ep[idx]]
    start, end = rows[0], rows[-1] + 1
    frames, pad = [], []
    for d in OFFSETS:
        q = idx + round(d * FPS)
        pad.append(q < start or q >= end)
        r = min(max(q, start), end - 1)
        frames.append(round((from_ts[r] + ts[r]) * FPS))
    return frames, pad


def _per_frame(video: str, tmp_path: Path) -> forebay.Dataset:
    ep, ts, from_ts = _episodes()
    out = str(tmp_path / "frames")
    forebay.index.table(
        out,
        {"media": [video] * len(ep), "episode": ep.tolist(), "video_time": (from_ts + ts).tolist()},
        file_columns={"media": forebay.index.File()},
    )
    return forebay.Dataset(out)


CLIPS = forebay.Clips(len(OFFSETS), offsets=OFFSETS, at="video_time", clamp="episode")


def _batches(
    ds: forebay.Dataset, units: forebay._UnitTable | None = None, mode: str = "cpu"
) -> list[dict[str, Any]]:
    """The batches of the public pipeline over CLIPS, or (`units`) of the video engine reading a
    hand-built table."""
    decode, device = MODES[mode]
    plan = forebay.Plan(
        ds,
        global_batch_size=4,
        seed=5,
        last=forebay.Last.PARTIAL,
        units=CLIPS if units is None else forebay.Clips(len(OFFSETS), offsets=OFFSETS),
    )
    if units is None:
        pipe = forebay.Pipeline(plan, forebay.Video(decode=decode))
    else:
        pipe = forebay.Pipeline(plan, _units=units)._add_video(
            frames=len(OFFSETS), offsets=OFFSETS, decode=decode
        )
    out = pipe.to_numpy() if device is None else pipe.to_torch(device)
    return [
        {
            k: np.asarray(v.cpu() if hasattr(v, "cpu") else v)
            for k, v in b.items()
            if k in ("video", "frame", "unit")
        }
        for _, b in out.epoch(0)
    ]


@pytest.mark.parametrize(
    "mode", ["cpu", pytest.param("cpu-to-cuda", marks=gpu), pytest.param("nvdec", marks=gpu)]
)
def test_anchored_clips_match_lerobot(video: str, tmp_path: Path, mode: str) -> None:
    ds = _per_frame(video, tmp_path)
    seen = 0
    for b in _batches(ds, mode=mode):
        for i, u in enumerate(b["unit"].tolist()):
            frames, pad = _lerobot(u)
            luma = (
                b["video"][i].reshape(len(OFFSETS), -1).astype(np.float64).mean(1)
            )  # (T, ...) grey frames
            np.testing.assert_allclose((luma - 16) / STEP, frames, atol=0.4)
            got = b["frame"][i]
            np.testing.assert_array_equal(got < 0, pad)
            np.testing.assert_array_equal(
                got[~np.asarray(pad)], np.asarray(frames)[~np.asarray(pad)]
            )
            seen += 1
    assert seen == sum(LENGTHS)


def test_anchored_clips_are_lerobot_pushts_unit_table(video: str, tmp_path: Path) -> None:
    """The compiled units equal lerobot_pusht's hand-built table (per frame: its anchor plus the
    first offset to a hair over the last frame, clamped to its episode), and both deliver the same
    frames."""
    ds = _per_frame(video, tmp_path)
    got = _units.unit_table(ds, CLIPS)
    ep, ts, from_ts = _episodes()
    period = 1.0 / FPS
    n_of = {e: n for e, n in enumerate(LENGTHS)}
    to_ts = np.asarray([from_ts[i] + n_of[int(ep[i])] * period for i in range(len(ep))])
    start = from_ts + ts + OFFSETS[0]
    end = start + (OFFSETS[-1] - OFFSETS[0]) + period * 1.001
    ref = forebay._UnitTable(
        video=(0,) * len(ep),
        start=tuple(start),
        end=tuple(end),
        clamp=tuple(zip(from_ts.tolist(), to_ts.tolist())),
    )
    np.testing.assert_allclose(got.start, ref.start, atol=1e-9)
    np.testing.assert_allclose(got.end, ref.end, atol=1e-9)
    assert got.clamp is not None and ref.clamp is not None
    np.testing.assert_allclose(np.asarray(got.clamp), np.asarray(ref.clamp), atol=1e-9)
    assert got.video == tuple(range(len(ep)))
    one = str(tmp_path / "one")
    forebay.index.files(one, [video], column="media")
    a, b = _batches(ds), _batches(forebay.Dataset(one), ref)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        for k in ("video", "frame", "unit"):
            np.testing.assert_array_equal(x[k], y[k], err_msg=k)


def test_refusals() -> None:
    with pytest.raises(ValueError, match="one offset per frame"):
        forebay.Clips(3, offsets=(0.0, 0.1))
    with pytest.raises(ValueError, match="anchors one clip per row"):
        forebay.Clips(2, at="t")
    with pytest.raises(ValueError, match="give at= too"):
        forebay.Clips(2, offsets=(0.0, 0.1), clamp="episode")
