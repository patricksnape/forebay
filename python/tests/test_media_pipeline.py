"""A media plan's steps delivered by the engines: the image engine reads its image steps and the
video engine its clip steps, each batch one key (frames, height, width) of that key's batch size, on
the CPU and on CUDA.

Checked against independent references: the plan's view (which rows each rank's slots hold, their
real slots and weights), ffmpeg's own decode of every video (each delivered frame shows the source
frame it names, spaced at the clip's rate) and PIL's decode of every image. A pipeline started at
any step (a resume) and the other rank deliver the plan's rows of their steps."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import _bind, _media

pytestmark = [
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg"),
    pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning"),
]

GPU = os.environ.get("FOREBAY_GPU_TESTS") == "1"
DEVICES = [None, pytest.param(0, marks=pytest.mark.skipif(not GPU, reason="FOREBAY_GPU_TESTS=1"))]

SIZES = ((64, 96), (96, 64))
TIERS = (17, 9)
BATCH = {(f, h, w): {1: 4, 17: 2, 9: 3}[f] for f in (1, *TIERS) for h, w in SIZES}
SRC_FPS, FPS = 10, 5.0


def _level(r: int, k: int) -> int:
    """The grey of frame k of video row r (an image row's: k = 0)."""
    return 20 + (7 * r + 11 * k) % 200


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> str:
    """40 rows: every third a video of 7 to 40 frames at 10 fps (each frame one grey), the others
    images; half landscape, half portrait."""
    d = tmp_path_factory.mktemp("media-pipeline")
    rows: dict[str, list[Any]] = {
        "image": [],
        "video": [],
        "frames": [],
        "fps": [],
        "width": [],
        "height": [],
    }
    for r in range(40):
        w, h = (96, 64) if r % 2 else (64, 96)
        if r % 3 == 0:
            n = (12, 20, 40, 7)[r % 4]
            frames = np.stack([np.full((h, w), _level(r, k), np.uint8) for k in range(n)])
            p = d / f"v{r}.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "gray",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    str(SRC_FPS),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-qp",
                    "0",
                    "-g",
                    "4",
                    "-pix_fmt",
                    "yuv420p",
                    str(p),
                ],
                input=frames.tobytes(),
                check=True,
            )
            rows["video"].append(str(p))
            rows["image"].append(None)
            for k in ("frames", "fps", "width", "height"):
                # The video's own, from its index.
                rows[k].append(None)
        else:
            p = d / f"i{r}.png"
            Image.fromarray(np.full((h, w, 3), _level(r, 0), np.uint8)).save(p)
            rows["image"].append(str(p))
            rows["video"].append(None)
            rows["frames"].append(1)
            rows["fps"].append(0.0)
            rows["width"].append(w)
            rows["height"].append(h)
    forebay.index.table(
        str(d / "ds"),
        rows,
        file_columns={"image": forebay.index.File(), "video": forebay.index.File()},
    )
    return str(d / "ds")


def _plan(
    ds: str, world: int = 1, rank: int = 0, last: forebay.Last = forebay.Last.WRAP
) -> _media.MediaPlan:
    plan = forebay.Plan(
        forebay.Dataset(ds), global_batch_size=4, world_size=world, rank=rank, seed=3, last=last
    )
    return _bind.media_plan(
        replace(
            plan,
            units=forebay.Clips(frames=TIERS, fps=FPS, column="video"),
            batching=forebay.Buckets(sizes=SIZES, batch=BATCH),
        )
    )


def _pipe(mp: _media.MediaPlan, device: int | None) -> forebay.Pipeline:
    p = forebay.Pipeline(mp.plan, forebay.Image("image"), forebay.Video("video"))
    return p.to_numpy() if device is None else p.to_numpy(device=device)


def _host(x: Any) -> np.ndarray:
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x)


def _reference_frames(ds: str, row: int) -> np.ndarray:
    """Every frame of video row `row`, decoded by ffmpeg (its own decoder, not forebay's), as means
    of RGB."""
    a = forebay.attributes(forebay.Dataset(ds))
    w, h = int(a["width"][row]), int(a["height"][row])
    path = Path(ds).parent / f"v{row}.mp4"
    out = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, h, w, 3).mean(axis=(1, 2, 3))


def _check_steps(
    ds: str, mp: _media.MediaPlan, got: list[tuple[int, dict[str, Any]]], rank: int
) -> None:
    refs: dict[int, np.ndarray] = {}
    for s, b in got:
        v = mp.view(1, s)
        mine = v["rank"] == rank
        rows, real = v["row"][mine], v["real"][mine]
        f, h, w = int(v["frames"][mine][0]), int(v["height"][mine][0]), int(v["width"][mine][0])
        assert b["row"].tolist() == rows.tolist(), s
        assert b["position"].tolist() == v["position"][mine].tolist(), s
        assert b["epoch"].tolist() == v["sample_epoch"][mine].tolist(), s
        assert b["real"].tolist() == real.tolist() and np.allclose(
            b["weight"], v["weight"][mine]
        ), s
        assert b["frames"] == f and b["medium"] == int(v["medium"][mine][0])
        px = _host(b["video"])
        assert px.shape == (len(rows), f, 3, h, w), s
        means = px.reshape(len(rows), f, -1).mean(axis=2)
        if f == 1:
            for i, r in enumerate(rows.tolist()):
                assert abs(means[i, 0] - _level(r, 0)) <= 1.0, (s, r)
            continue
        idx = _host(b["frame"]).reshape(len(rows), f)
        for i, r in enumerate(rows.tolist()):
            # Frames at the clip's rate.
            assert (np.diff(idx[i]) == SRC_FPS / FPS).all(), (
                s,
                r,
                idx[i],
            )
            ref = refs.setdefault(r, _reference_frames(ds, r))
            np.testing.assert_allclose(means[i], ref[idx[i]], atol=2.0, err_msg=f"step {s} row {r}")


@pytest.mark.parametrize("device", DEVICES)
def test_each_step_is_its_engines_batch_of_the_plan(ds: str, device: int | None) -> None:
    """Two epochs, step by step: the plan's rows, real slots and weights, each key's shape and batch
    size, and the pixels the references decode."""
    mp = _plan(ds)
    pipe = _pipe(mp, device)
    got = [x for e in range(2) for x in pipe.epoch(e)]
    assert [s for s, _ in got] == list(range(mp.epoch_bounds(1)[1]))
    assert {b["medium"] for _, b in got} == {0, 1}
    assert {b["frames"] for _, b in got} == {1, *TIERS}
    _check_steps(ds, mp, got, 0)


@pytest.mark.parametrize("device", DEVICES)
def test_partial_delivers_fillers_and_drop_whole_steps(ds: str, device: int | None) -> None:
    """`Last.PARTIAL` ends an epoch with filler slots of weight 0; `Last.DROP` delivers only whole
    batches."""
    for last in (forebay.Last.PARTIAL, forebay.Last.DROP):
        mp = _plan(ds, last=last)
        got = list(_pipe(mp, device).epoch(0))
        _check_steps(ds, mp, got, 0)
        fillers = sum(int((~b["real"]).sum()) for _, b in got)
        assert (fillers > 0) == (last is forebay.Last.PARTIAL)


def test_a_resume_and_the_other_rank_deliver_their_plan(ds: str) -> None:
    """A pipeline started at a later step (as a resume starts) delivers the plan's steps from there,
    and rank 1 of two delivers its own part of each step."""
    mp = _plan(ds)
    pipe = _pipe(mp, None)
    it = pipe.steps(start_step=5)
    _check_steps(ds, mp, [next(it) for _ in range(6)], 0)
    it.close()
    two = _plan(ds, world=2, rank=1)
    it = _pipe(two, None).steps(start_step=0)
    _check_steps(ds, two, [next(it) for _ in range(8)], 1)
    it.close()


def test_a_media_pipeline_reads_one_image_and_one_video_column(ds: str) -> None:
    mp = _plan(ds)
    with pytest.raises(ValueError, match=r"forebay.Bytes\('text'\) reads Rows"):
        forebay.Pipeline(
            mp.plan, forebay.Image("image"), forebay.Video("video"), forebay.Bytes("text")
        )


def test_a_media_plan_finds_where_a_row_is_delivered(ds: str) -> None:
    """`positions_of` and `item_at` of a media plan: the row's sample, as its step delivers it."""
    pipe = _pipe(_plan(ds), None)
    rows = pipe._media.view(8, 0)
    row = int(rows["row"][rows["real"] & (rows["rank"] == 0)][0])
    (position, *_) = pipe.positions_of(row, epochs=[0])
    item = pipe.item_at(position)
    assert int(item["row"]) == row and int(item["position"]) == position
    v = pipe.plan.view(steps=item["step"] + 1)
    assert position in v.samples["position"].tolist()
