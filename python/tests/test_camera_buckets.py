"""Several video columns (cameras) with buckets: every camera of a clip is batched at the first camera's bucket of
it, so a step holds one bucket in every camera.

Reference: each camera read alone with `bucket_of=` the buckets computed in plain Python from the first camera's
sizes in the manifest (the nearest aspect ratio, log scale) delivers the same rows, frames and pixels as the joined
cameras; the side camera's own aspect ratios would choose other buckets."""

from __future__ import annotations

import math
import shutil
import subprocess

import numpy as np
import pytest

import forebay

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

BUCKETS = ((48, 64), (64, 48))


@pytest.fixture(scope="module")
def cameras(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Eight one-second videos per camera: `media` alternately landscape and portrait, `side` the other way round (so
    each side video's own aspect ratio is nearest the other bucket)."""
    d = tmp_path_factory.mktemp("camera-buckets")
    cols: dict[str, list[str]] = {"media": [], "side": []}
    for i in range(8):
        for name, wide in (("media", i % 2 == 0), ("side", i % 2 == 1)):
            w, h = (80, 48) if wide else (48, 80)
            p = str(d / f"{name}{i}.mp4")
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    f"testsrc2=duration=1:size={w}x{h}:rate=16,hue=h={40 * i}",
                    "-c:v",
                    "libx264",
                    "-g",
                    "8",
                    "-pix_fmt",
                    "yuv420p",
                    p,
                ],
                check=True,
            )
            cols[name].append(p)
    forebay.index.table(str(d / "ds"), cols, file_columns={c: forebay.index.File() for c in cols})
    return str(d / "ds")


def _buckets(ds: str) -> list[int]:
    """Each row's bucket from the first camera's size: the nearest aspect ratio, log scale."""
    a = forebay.attributes(forebay.Dataset(ds))
    out = []
    for w, h in zip(a["width"].tolist(), a["height"].tolist()):
        d = [abs(math.log(w / h) - math.log(bw / bh)) for bh, bw in BUCKETS]
        out.append(d.index(min(d)))
    return out


def _plan(ds: str, of: list[int] | None = None) -> forebay.Plan:
    return forebay.Plan(
        forebay.Dataset(ds),
        global_batch_size=2,
        seed=1,
        units=forebay.Clips(frames=4),
        batching=forebay.Buckets(sizes=BUCKETS, of=of),
    )


def test_cameras_share_the_first_cameras_bucket(cameras: str) -> None:
    ref = _buckets(cameras)
    joined = (
        forebay.Pipeline(
            _plan(cameras), forebay.Video("media", name="media"), forebay.Video("side", name="side")
        )
        .transform(forebay.Resize(None), columns=("media", "side"))
        .to_numpy()
    )
    got = list(joined.epoch(0))
    assert len(got) == 4
    alone = {
        c: list(
            forebay.Pipeline(_plan(cameras, ref), forebay.Video(c))
            .transform(forebay.Resize(None))
            .to_numpy()
            .epoch(0)
        )
        for c in ("media", "side")
    }
    own = {
        forebay.keys.camera_key("media", "frame"): ("media", "frame"),
        forebay.keys.camera_key("side", "frame"): ("side", "frame"),
    }
    for k, (s, b) in enumerate(got):
        rows = b["row"].tolist()
        assert len({ref[r] for r in rows}) == 1, "a step is one bucket"
        h, w = BUCKETS[ref[rows[0]]]
        for c in ("media", "side"):
            assert np.asarray(b[c]).shape == (2, 4, 3, h, w)
            a = alone[c][k][1]
            assert a["row"].tolist() == rows
            np.testing.assert_array_equal(np.asarray(b[c]), np.asarray(a["video"]), err_msg=c)
        for key, (c, part) in own.items():
            np.testing.assert_array_equal(np.asarray(b[key]), np.asarray(alone[c][k][1][part]))
