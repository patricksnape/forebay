"""Cameras of one row show the same moment, and trimmed videos show only their visible frames."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay.keys import camera_key

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

FPS = 16


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


def _video(path: Path, seconds: float, gop: int = 8) -> str:
    source = f"testsrc2=duration={seconds}:size=64x48:rate={FPS}"
    x264 = ["-c:v", "libx264", "-bf", "0", "-g", str(gop), "-sc_threshold", "0"]
    _ffmpeg("-f", "lavfi", "-i", source, *x264, "-pix_fmt", "yuv420p", str(path))
    return str(path)


@pytest.fixture(scope="module")
def cameras(tmp_path_factory: pytest.TempPathFactory) -> forebay.Dataset:
    """Four rows of a 5 s front video beside a side video one frame, or a second, shorter, with
    keyframes elsewhere."""
    d = tmp_path_factory.mktemp("cameras")
    rows: dict[str, list[str]] = {"front": [], "side": []}
    for i in range(4):
        rows["front"].append(_video(d / f"front{i}.mp4", 5.0))
        rows["side"].append(_video(d / f"side{i}.mp4", 5.0 - (1 / FPS if i % 2 else 1.0), gop=20))
    files = {c: forebay.index.File() for c in rows}
    return forebay.index.table(str(d / "ds"), rows, file_columns=files).dataset


@pytest.mark.parametrize(
    "clips",
    [
        forebay.Clips(frames=8, stride=2, column="front"),
        forebay.Clips(frames=8, fps=8, column="front"),
        forebay.Clips(frames=8, stride=2, column="front", align=forebay.Align.KEYFRAME),
        forebay.Clips(frames=8, stride=2, column="front", tile=forebay.Tile(1.0)),
    ],
    ids=["stride", "fps", "keyframe", "tile"],
)
def test_cameras_show_the_same_moment(cameras: forebay.Dataset, clips: forebay.Clips) -> None:
    plan = forebay.Plan(cameras, global_batch_size=4, seed=0, units=clips)
    pipe = forebay.Pipeline(
        plan, forebay.Video("front", name="front"), forebay.Video("side", name="side")
    ).to_numpy()
    seen = set()
    for step, b in pipe.steps():
        front = np.asarray(b[camera_key("front", "frame")])
        side = np.asarray(b[camera_key("side", "frame")])
        both = (front >= 0) & (side >= 0)
        # (past its end the shorter video repeats its last frame)
        last = np.where(np.asarray(b["row"]) % 2, 5 * FPS - 2, 4 * FPS - 1)[:, None]
        assert (side == np.minimum(front, last))[both].all(), (front, side)
        seen.update(front[:, 0].tolist())
        if step == 15:
            break
    assert len(seen) > 3


def test_a_trimmed_video_shows_no_hidden_frames(tmp_path: Path) -> None:
    """A cut without re-encoding keeps the frames from the keyframe before it, marked hidden."""
    whole = _video(tmp_path / "whole.mp4", 8.0, gop=80)
    cut = str(tmp_path / "cut.mp4")
    _ffmpeg("-ss", "3", "-i", whole, "-t", "4", "-c", "copy", cut)
    ds = forebay.index.table(
        str(tmp_path / "ds"), {"media": [cut]}, file_columns={"media": forebay.index.File()}
    ).dataset
    attrs = forebay.attributes(ds)
    assert abs(int(attrs["frames"][0]) - 4 * FPS) <= 2 and abs(attrs["fps"][0] - FPS) < 0.1
    plan = forebay.Plan(ds, global_batch_size=4, seed=0, units=forebay.Clips(frames=8, stride=2))
    for step, b in forebay.Pipeline(plan, forebay.Video()).to_numpy().steps():
        frames = np.asarray(b["frame"])
        assert (np.diff(frames, axis=1) == 2).all(), frames
        if step == 20:
            break
