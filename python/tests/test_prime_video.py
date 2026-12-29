"""prime_for over a video column with any name, written to a path relative to the current directory,
reads back through the same pipeline. GPU: FOREBAY_GPU_TESTS=1, an NVIDIA GPU and ffmpeg."""

import os
import shutil
import subprocess

import pytest

import forebay as fb
from forebay import _forebay

pytestmark = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1"
    or not _forebay.HAS_CUDA
    or not shutil.which("ffmpeg"),
    reason="needs FOREBAY_GPU_TESTS=1, an NVIDIA GPU and ffmpeg",
)


def test_prime_for_named_video_column_relative_out(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)
    os.makedirs("videos")
    for i in range(3):
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=duration=2:size=96x96:rate=16,hue=h={40 * i}",
                "-c:v",
                "libx264",
                "-g",
                "16",
                "-pix_fmt",
                "yuv420p",
                f"videos/{i}.mp4",
            ],
            check=True,
        )
    fb.index.table(
        "ds",
        {"front": [os.path.abspath(f"videos/{i}.mp4") for i in range(3)], "label": [0, 1, 2]},
        file_columns={"front": fb.index.File()},
    )
    p = fb.Pipeline(
        fb.Plan(
            fb.Dataset("ds"), global_batch_size=2, seed=0, units=fb.Clips(frames=4, column="front")
        ),
        fb.Video("front"),
    ).transform(fb.Resize((64, 64)))
    specs, _, _ = fb.priming.plan_prime(p)
    assert list(specs) == ["front"]
    # testsrc patterns fall under the PSNR floor.
    r = fb.priming.prime_for(p, "primed", verify=0)
    it = r.pipeline.to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2))).steps()
    _, b = next(it)
    it.close()
    assert b["video"].shape == (2, 4, 3, 64, 64) and b["video"].any()


def test_per_video_gops_go_through_the_shard_plan(tmp_path, monkeypatch):
    """A `{source row: seconds}` GOP map is saved with the plan (gops.arrow) and each video encodes
    at its own."""
    from forebay import _shards

    monkeypatch.chdir(tmp_path)
    os.makedirs("videos")
    for i in range(3):
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=duration=2:size=96x96:rate=16,hue=h={40 * i}",
                "-c:v",
                "libx264",
                "-g",
                "32",
                "-pix_fmt",
                "yuv420p",
                f"videos/{i}.mp4",
            ],
            check=True,
        )
    fb.index.table(
        "ds",
        {"video": [os.path.abspath(f"videos/{i}.mp4") for i in range(3)], "label": [0, 1, 2]},
        file_columns={"video": fb.index.File()},
    )
    gops = {0: 0.25, 1: 0.5, 2: 1.0}
    r = fb.prime(
        fb.Dataset("ds"),
        "primed",
        transcode={"video": fb.writer.Video(gop=gops)},
        verify=3,
        file_mb=0,
        group_rows=1,
    )
    assert all(v["ok"] for v in (r.verify or {}).values())
    spec = _shards.load(os.path.abspath("primed"))
    assert spec.shards == 3 and spec.transcode["video"].gop == gops
    # Two passes: the rebuilt media indexes travel through the staging files with their videos.
    r2 = fb.prime(
        fb.Dataset("ds"),
        "primed2",
        transcode={"video": fb.writer.Video(gop=gops)},
        verify=3,
        file_mb=0,
        group_rows=1,
        passes=2,
    )
    assert all(v["ok"] for v in (r2.verify or {}).values())
    p = fb.Pipeline(
        fb.Plan(
            fb.Dataset("primed"),
            global_batch_size=3,
            seed=0,
            shuffle=fb.Shuffle.NONE,
            units=fb.Clips(frames=4, column="video"),
        ),
        fb.Video("video"),
    ).transform(fb.Resize((64, 64)))
    it = p.to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2))).steps()
    _, b = next(it)
    it.close()
    assert b["video"].shape == (3, 4, 3, 64, 64) and b["video"].any()


def test_primed_pipeline_keeps_units_crop_boxes_and_buckets(tmp_path, monkeypatch):
    """Annotated spans with crop boxes, and per-video buckets are keyed by the source's rows and its
    pixels: on the primed dataset (rows reordered, videos downscaled to what the buckets need) they
    follow their videos, the boxes scaled, so the clips are the same clips."""
    import numpy as np

    monkeypatch.chdir(tmp_path)
    os.makedirs("videos")
    # (w, h).
    sizes = [(160, 120), (96, 128), (128, 96)]
    for i, (w, h) in enumerate(sizes):
        # (smooth and position-coded: red = x, green = y; a crop off by a few pixels shows)
        src = (
            f"nullsrc=s={w}x{h}:d=3:r=16,geq=r='X*255/W':g='Y*255/H':"
            f"b='128+100*sin(T*2+{i})',format=yuv420p"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                src,
                "-c:v",
                "libx264",
                "-g",
                "16",
                f"videos/{i}.mp4",
            ],
            check=True,
        )
    fb.index.table(
        "ds",
        {"media": [os.path.abspath(f"videos/{i}.mp4") for i in range(3)], "label": [0, 1, 2]},
        file_columns={"media": fb.index.File()},
    )
    shapes, buckets = [(4, 48, 64), (4, 64, 48)], [0, 1, 0]
    boxes = [(16.0, 12.0, 144.0, 108.0), (0.0, 0.0, 96.0, 128.0), (8.0, 6.0, 120.0, 90.0)]
    vid = (2, 0, 0, 1)
    ds = fb.Dataset("ds")
    _, keys = fb.annotations.row_keys(ds)
    ann = fb.annotations.annotate(ds, "spans")
    ann.from_table(
        {
            "key": [keys[v] for v in vid],
            "t0": [0.0, 0.5, 1.5, 0.25],
            "t1": [1.0, 1.5, 2.5, 1.25],
            **{c: [boxes[v][i] for v in vid] for i, c in enumerate(fb.units.box_columns("box"))},
        },
        on="key",
        start="t0",
        end="t1",
    )
    ann.commit()
    plan = fb.Plan(
        fb.Dataset("ds"),
        global_batch_size=1,
        seed=3,
        units=fb.Clips(frames=4, fps=8, within="spans"),
        batching=fb.Buckets(sizes=shapes, of=buckets),
    )
    p = fb.Pipeline(plan, fb.Video()).transform(fb.CropBox("box"))
    specs, _, notes = fb.priming.plan_prime(p)
    # A downscale.
    assert specs["media"].short_side is not None and specs["media"].short_side < 96, notes
    r = fb.priming.prime_for(p, "primed")
    to_source = fb.source_rows(r.pipeline)
    tuning = fb.Tuning(loader=fb.tuning.Loader(threads=2))

    def clips(pipe, rows_of):
        it = pipe.to_numpy(0, tuning=tuning).steps()
        out = [
            (
                int(rows_of[int(b["row"][0])]),
                float(b["start"][0]),
                np.asarray(b["video"])[0],
                np.asarray(b["crop"])[0],
            )
            for _, (_, b) in zip(range(8), it)
        ]
        it.close()
        return out

    a, b = clips(p, np.arange(3)), clips(r.pipeline, to_source)
    primed_w = {
        int(to_source[x["_row"]]): x["width"]
        for x in fb.Dataset("primed").sql("SELECT _row, width FROM labels")
    }
    for (ra, sa, va, ca), (rb, sb, vb, cb) in zip(a, b):
        # The same unit, the same start.
        assert ra == rb and abs(sa - sb) < 1e-6
        assert va.shape == vb.shape and np.abs(va.astype(int) - vb.astype(int)).mean() < 3
        s = primed_w[ra] / sizes[ra][0]
        # x, y, w, h of the crop, in the primed video's pixels.
        assert np.allclose(cb, ca * s, atol=1.0)


def test_prime_video_disables_bframes_and_can_keep_source_h264(tmp_path, monkeypatch):
    """Re-encoded primes emit no B-frames (-bf 0), and choose_gop keeps H.264 sources verbatim
    when they are cheapest to decode within budget."""
    monkeypatch.chdir(tmp_path)
    os.makedirs("videos")
    for i in range(3):
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=duration=2:size=96x96:rate=16,hue=h={40 * i}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-g",
                "8",
                "-bf",
                "0",
                "-pix_fmt",
                "yuv420p",
                f"videos/{i}.mp4",
            ],
            check=True,
        )
    fb.index.table(
        "ds",
        {"media": [os.path.abspath(f"videos/{i}.mp4") for i in range(3)]},
        file_columns={"media": fb.index.File()},
    )
    ds = fb.Dataset("ds")
    p = fb.Pipeline(
        fb.Plan(ds, global_batch_size=2, seed=0, units=fb.Clips(frames=4)),
        fb.Video("media"),
    )
    # 1. Re-encoding with an explicit GOP disables B-frames.
    r_enc = fb.prime(
        ds,
        "enc",
        transcode={"media": fb.writer.Video(gop=1.0)},
        verify=0,
    )
    rows, objs, _ = fb._manifest.read_manifest("enc")
    enc_file = os.path.join("enc", "data", os.path.basename(objs[0]))
    with open(enc_file, "rb") as f:
        f.seek(int(rows["media_offset"][0]))
        blob = f.read(int(rows["media_len"][0]))
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pict_type",
            "-of",
            "csv=p=0",
            "-",
        ],
        input=blob,
    ).decode()
    assert "B" not in out.splitlines()
    assert r_enc.transcoded
    # 2. When source H.264 beats the offered candidates within budget, keep it verbatim.
    r_keep = fb.prime(
        ds,
        "keep",
        order=p,
        transcode={
            "media": fb.writer.Video(
                gop=fb.options.Gop.AUTO, candidates=(1.0, 2.0), budget=3.0, pipeline=p
            )
        },
        verify=3,
    )
    assert r_keep.gop["media"].chosen is None
    assert r_keep.transcoded == {}
    assert r_keep.verify["media"]["mode"] == "bytes" and r_keep.verify["media"]["ok"]


def test_sample_pipe_keeps_all_units_of_a_shared_video(tmp_path, monkeypatch):
    """Frame-indexed datasets share one MP4 across many rows; _sample_pipe must keep every unit
    whose video blob is in the sample, not just row 0."""
    monkeypatch.chdir(tmp_path)
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=96x96:rate=10",
            "-c:v",
            "libx264",
            "-g",
            "10",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "shared.mp4",
        ],
        check=True,
    )
    vp = os.path.abspath("shared.mp4")
    fb.index.table(
        "ds",
        {
            "media": [vp] * 10,
            "episode": [0] * 10,
            "frame_index": list(range(10)),
            "video_time": [i * 0.1 for i in range(10)],
        },
        file_columns={"media": fb.index.File()},
    )
    rows_tbl, _, _ = fb._manifest.read_manifest("ds")
    p = fb.Pipeline(
        fb.Plan(
            fb.Dataset("ds"),
            global_batch_size=2,
            seed=0,
            units=fb.Clips(
                frames=3,
                offsets=[-0.1, 0.0, 0.2],
                at=fb.RowTime("video_time", clamp="episode"),
            ),
        ),
        fb.Video("media"),
    )
    sp = fb.gop._sample_pipe(p, "ds", [0], "media", rows_tbl=rows_tbl)
    assert len(sp._units.video) == 10
    assert set(sp._units.video) == {0}
