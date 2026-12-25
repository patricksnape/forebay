"""forebay.trace's spans of the planner, the shared feeds, the join and the Python per-batch work.

Each is found in a trace of a pipeline that runs it."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import _bind, writer

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _spans(path: Path, pipe: forebay.Pipeline, steps: int) -> set[str]:
    """The span names of a trace of `steps` steps of `pipe`."""
    it = pipe.steps()
    with forebay.trace(path):
        for _ in range(steps):
            next(it)
    it.close()
    return {e["name"] for e in json.loads(path.read_text())["traceEvents"] if e["ph"] == "X"}


def test_a_windowed_join_traces_its_plan_its_shared_feed_and_its_join(tmp_path: Path) -> None:
    rows = []
    for i in range(16):
        Image.new("RGB", (16, 16), (i, i, i)).save(tmp_path / f"{i}.png")
        (tmp_path / f"{i}.bin").write_bytes(bytes([i]) * 4096)
        rows.append({"image": str(tmp_path / f"{i}.png"), "mask": str(tmp_path / f"{i}.bin")})
    forebay.index.table(
        str(tmp_path / "ds"),
        rows,
        file_columns={k: forebay.index.File() for k in ("image", "mask")},
    )
    plan = forebay.Plan(
        forebay.Dataset(str(tmp_path / "ds")),
        global_batch_size=4,
        seed=0,
        shuffle=forebay.StorageWindow(reuse=2, pool_mb=1, block_mb=1),
    )
    pipe = forebay.Pipeline(
        plan, forebay.Image(), forebay.Tensor("mask", dtype=forebay.DType.UINT8, shape=(4096,))
    )
    got = _spans(tmp_path / "t.json", pipe.to_numpy(), 6)
    want = {
        "join.wait",
        "join.settle",
        "join.resolve",
        "join.lock",
        "join.export",
        "feed.tap.wait",
        "feed.tap.plan",
        "plan.group",
        "plan.window.batch",
        "plan.window.epoch",
        "plan.window.compose",
        "python.join.merge",
        "python.per_step",
        "python.export",
        "python.wait",
    }
    assert want <= got, want - got


def test_list_fields_trace_their_gather(tmp_path: Path) -> None:
    schema = {"uid": np.int64, "hist": writer.List(np.int64)}
    writer.write(
        str(tmp_path / "ds"),
        schema,
        [{"uid": list(range(32)), "hist": [[i] * (i % 4) for i in range(32)]}],
    )
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=8, seed=0)
    got = _spans(
        tmp_path / "t.json", forebay.Pipeline(plan, forebay.Fields("uid", "hist")).to_numpy(), 3
    )
    assert {"python.lists.gather", "python.per_step"} <= got, got


def _video(path: Path, frames: int, hue: int) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=duration={frames / 10}:size=64x48:rate=10,hue=h={hue}",
            "-c:v",
            "libx264",
            "-g",
            "4",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


@needs_ffmpeg
def test_a_media_plan_traces_its_steps_and_its_feeds(tmp_path: Path) -> None:
    rows: dict[str, list[Any]] = {
        "image": [],
        "video": [],
        "frames": [],
        "fps": [],
        "width": [],
        "height": [],
    }
    for r in range(12):
        if r % 3 == 0:
            _video(tmp_path / f"v{r}.mp4", 20, 30 * r)
            rows["video"].append(str(tmp_path / f"v{r}.mp4"))
            rows["image"].append(None)
            for k in ("frames", "fps", "width", "height"):
                # The video's own, from its index.
                rows[k].append(None)
        else:
            Image.new("RGB", (64, 48), (r, r, r)).save(tmp_path / f"i{r}.png")
            rows["image"].append(str(tmp_path / f"i{r}.png"))
            rows["video"].append(None)
            for k, v in (("frames", 1), ("fps", 0.0), ("width", 64), ("height", 48)):
                rows[k].append(v)
    forebay.index.table(
        str(tmp_path / "ds"),
        rows,
        file_columns={"image": forebay.index.File(), "video": forebay.index.File()},
    )
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=2, seed=3)
    mp = _bind.media_plan(
        replace(
            plan,
            units=forebay.Clips(frames=(9,), fps=5.0, column="video"),
            batching=forebay.Buckets(sizes=((48, 64),), batch={(1, 48, 64): 2, (9, 48, 64): 2}),
        )
    )
    pipe = forebay.Pipeline(mp.plan, forebay.Image("image"), forebay.Video("video")).to_numpy()
    got = _spans(tmp_path / "t.json", pipe, 6)
    want = {
        "media.group",
        "plan.media.step",
        "plan.media.epoch",
        "python.media.step",
        "python.batch",
    }
    assert want <= got, want - got


@needs_ffmpeg
def test_cameras_trace_their_shared_clip_groups(tmp_path: Path) -> None:
    media, side = [], []
    for i in range(4):
        for name, out in (("m", media), ("s", side)):
            _video(tmp_path / f"{name}{i}.mp4", 10, 60 * i)
            out.append(str(tmp_path / f"{name}{i}.mp4"))
    forebay.index.table(
        str(tmp_path / "ds"),
        {"media": media, "side": side},
        file_columns={"media": forebay.index.File(), "side": forebay.index.File()},
    )
    plan = forebay.Plan(
        forebay.Dataset(str(tmp_path / "ds")),
        global_batch_size=2,
        seed=0,
        units=forebay.Clips(frames=2),
    )
    got = _spans(
        tmp_path / "t.json",
        forebay.Pipeline(
            plan, forebay.Video("media", name="media"), forebay.Video("side", name="side")
        ).to_numpy(),
        3,
    )
    assert {"video.clip_groups", "feed.tap.plan", "join.wait", "python.join.merge"} <= got, got
