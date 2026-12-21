"""Plan(draws=): exact repeats, and the video GPU pool that keeps them. Under PER_EPOCH a repeated video's clips
within an epoch are the same clip, keyed by its draw key, so the pool (modelled by Pipeline.view on the CPU, as the lane
places it) serves them, evicting by the plan's next use."""

import shutil
import subprocess

import numpy as np
import pytest

import forebay


@pytest.fixture(scope="module")
def vds(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    d = tmp_path_factory.mktemp("draws_vids")
    paths = []
    for i in range(6):
        p = str(d / f"{i}.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=duration=6:size=64x48:rate=16",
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
        paths.append(p)
    out = str(d / "ds")
    forebay.index.table(
        out,
        {"media": paths, "label": [0] * 6, "w": [4.0, 1.0, 1.0, 1.0, 1.0, 1.0]},
        file_columns={"media": forebay.index.File()},
    )
    return out


def _view(vds, draws):
    plan = forebay.Plan(
        forebay.Dataset(vds),
        global_batch_size=3,
        seed=0,
        weights=forebay.Weight("w"),
        draws=draws,
        units=forebay.Clips(frames=4),
    )
    pipe = forebay.Pipeline(plan, forebay.Video()).transform(forebay.Resize((16, 16)))
    pipe = pipe.tuned(forebay.Tuning(video=forebay.tuning.Video(gpu_pool_mb=1)))
    return pipe.view(
        steps=12, resolve=True
    ).samples  # (as this pipeline reads it: its tuning sizes the pool)


def test_exact_repeats_are_served_by_the_video_pool(vds):
    per_use, per_epoch = _view(vds, forebay.Draws.PER_USE), _view(vds, forebay.Draws.PER_EPOCH)
    # Video 0 is used about four times an epoch: per epoch its uses in an epoch are one clip.
    for sm in (per_epoch,):
        rows, epochs, t0 = (np.asarray(sm[k]) for k in ("row", "epoch", "t0"))
        for e in np.unique(epochs):
            starts = t0[(rows == 0) & (epochs == e)]
            assert len(starts) >= 2 and np.all(starts == starts[0])
    hits = lambda sm: int(np.asarray(sm["pool_hit"]).sum())  # noqa: E731
    assert hits(per_epoch) > hits(per_use)
    # Every repeat hits: all of video 0's uses but each epoch's first (the other videos have one use an epoch).
    rows, epochs = np.asarray(per_epoch["row"]), np.asarray(per_epoch["epoch"])
    assert hits(per_epoch) == (rows == 0).sum() - len(np.unique(epochs[rows == 0]))
