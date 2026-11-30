"""prime_for over a video column with any name, written to a path relative to the current directory, reads back
through the same pipeline. GPU: FOREBAY_GPU_TESTS=1, an NVIDIA GPU and ffmpeg."""
import os
import shutil
import subprocess

import pytest

import forebay as fb
from forebay import _forebay

pytestmark = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA or not shutil.which("ffmpeg"),
    reason="needs FOREBAY_GPU_TESTS=1, an NVIDIA GPU and ffmpeg")


def test_prime_for_named_video_column_relative_out(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)
    os.makedirs("videos")
    for i in range(3):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"testsrc=duration=2:size=96x96:rate=16,hue=h={40 * i}", "-c:v", "libx264", "-g", "16",
                        "-pix_fmt", "yuv420p", f"videos/{i}.mp4"], check=True)
    fb.index.table("ds", {"front": [os.path.abspath(f"videos/{i}.mp4") for i in range(3)], "label": [0, 1, 2]},
                files={"front": fb.index.File()})
    p = fb.Pipeline(fb.Plan(fb.Dataset("ds"), batch=2, seed=0)).video(frames=4, size=(64, 64), column="front")
    specs, _, _ = fb.plan_prime(p)
    assert list(specs) == ["front"]
    r = fb.prime_for(p, "primed", verify=2)
    it = iter(r.pipeline.to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2))))
    _, b = next(it)
    it.close()
    assert b["video"].shape == (2, 4, 3, 64, 64) and b["video"].any()


def test_per_video_gops_go_through_the_shard_plan(tmp_path, monkeypatch):
    """A `{source row: seconds}` GOP map is saved with the plan (gops.arrow) and each video encodes at its own."""
    from forebay import _shards

    monkeypatch.chdir(tmp_path)
    os.makedirs("videos")
    for i in range(3):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"testsrc=duration=2:size=96x96:rate=16,hue=h={40 * i}", "-c:v", "libx264", "-g", "32",
                        "-pix_fmt", "yuv420p", f"videos/{i}.mp4"], check=True)
    fb.index.table("ds", {"video": [os.path.abspath(f"videos/{i}.mp4") for i in range(3)], "label": [0, 1, 2]},
                   files={"video": fb.index.File()})
    gops = {0: 0.25, 1: 0.5, 2: 1.0}
    r = fb.prime(fb.Dataset("ds"), "primed", transcode={"video": fb.Video(gop=gops)}, verify=3, file_mb=0,
                 group_rows=1)
    assert all(v["ok"] for v in (r.verify or {}).values())
    spec = _shards.load(os.path.abspath("primed"))
    assert spec.shards == 3 and spec.transcode["video"].gop == gops
    # Two passes: the rebuilt media indexes travel through the staging files with their videos.
    r2 = fb.prime(fb.Dataset("ds"), "primed2", transcode={"video": fb.Video(gop=gops)}, verify=3, file_mb=0,
                  group_rows=1, passes=2)
    assert all(v["ok"] for v in (r2.verify or {}).values())
    p = fb.Pipeline(fb.Plan(fb.Dataset("primed"), batch=3, seed=0, shuffle=fb.Shuffle.NONE)).video(
        frames=4, size=(64, 64), column="video")
    it = iter(p.to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2))))
    _, b = next(it)
    it.close()
    assert b["video"].shape == (3, 4, 3, 64, 64) and b["video"].any()
