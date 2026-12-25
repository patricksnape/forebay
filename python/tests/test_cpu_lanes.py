"""The CPU path of the video, audio, tensor and patch lanes (and Fields(rows=RowOffsets)).

Batches made with no GPU (to_numpy(), to_torch("cpu"), or no to_*() call). These tests need no GPU
and pass with CUDA_VISIBLE_DEVICES=""; the comparisons against the GPU lanes need
FOREBAY_GPU_TESTS=1."""

import os
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import forebay as fb
from forebay import _forebay

pytestmark = pytest.mark.skipif(not hasattr(_forebay, "VideoLane"), reason="needs forebay's engine")
gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1",
    reason="needs FOREBAY_GPU_TESTS=1 (compares with the GPU lanes)",
)
media = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def _take(p, n=2):
    out = []
    it = p.steps()
    for _, b in it:
        out.append(b)
        if len(out) == n:
            break
    it.close()
    return out


def _run(code, **env):
    r = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, **env},
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return r.stdout


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


#: name -> (encoder options, pixel format): codecs / layouts the CPU video lane decodes.
_CODECS = {
    "h264": (["-c:v", "libx264"], "yuv420p"),
    "hevc": (["-c:v", "libx265", "-x265-params", "log-level=error"], "yuv420p"),
    "av1": (["-c:v", "libsvtav1", "-svtav1-params", "verbosity=0"], "yuv420p"),
    "h264_444_bt709": (["-c:v", "libx264", "-colorspace", "bt709"], "yuv444p"),
}


@pytest.fixture(scope="module")
def vds(tmp_path_factory):
    """Two videos per codec (3 s, 96 x 80 at 16 fps, GOP 16; the second wider, 128 x 72).

    Also a 16 kHz AAC track and a second camera column; labels by codec; two crop boxes per row:
    `pad` (partly past the frame) and `box`."""
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")

    d = tmp_path_factory.mktemp("vids")
    front, side, labels = [], [], []
    for c, (name, (enc, pix)) in enumerate(_CODECS.items()):
        for k, size in enumerate(("96x80", "128x72")):
            for cam, src in (("front", "testsrc2"), ("side", "smptebars")):
                p = str(d / f"{name}_{k}_{cam}.mp4")
                _ffmpeg(
                    "-f",
                    "lavfi",
                    "-i",
                    f"{src}=duration=3:size={size}:rate=16",
                    "-f",
                    "lavfi",
                    "-i",
                    f"sine=frequency={220 * (c + 1)}:sample_rate=16000:duration=3",
                    *enc,
                    "-g",
                    "16",
                    "-pix_fmt",
                    pix,
                    "-c:a",
                    "aac",
                    "-shortest",
                    p,
                )
                (front if cam == "front" else side).append(p)
            labels.append(c)
    out = str(d / "ds")
    n = len(front)
    boxes = {
        f"{name}_{a}": [v] * n
        for name, box in (("pad", (-20, -10, 60, 50)), ("box", (4, 2, 90, 70)))
        for a, v in zip(("x0", "y0", "x1", "y1"), box)
    }
    fb.index.table(
        out,
        {"media": front, "side": side, "label": labels, **boxes},
        file_columns={"media": fb.index.File(), "side": fb.index.File()},
    )
    return out


def _video(vds, batch=4, plan=None, ops=(fb.Resize((48, 64)),), clips=None, **video):
    """The video pipeline: `plan`, `clips` (4 frames) and `video` are the options of each."""
    plan = dict(plan or dict(seed=1))
    plan.setdefault("units", fb.Clips(**{"frames": 4, **(clips or {})}))
    return fb.Pipeline(
        fb.Plan(fb.Dataset(vds), global_batch_size=batch, **plan), fb.Video(**video)
    ).transform(*ops)


@media
def test_video_default_is_host_numpy_without_cuda(vds):
    out = _run(
        f"""
        import sys
        import numpy as np
        import forebay as fb
        p = fb.Pipeline(fb.Plan(fb.Dataset({vds!r}), global_batch_size=4, seed=1, units=fb.Clips(frames=4)),
                        fb.Video()).transform(fb.Resize((48, 64)))
        it = p.steps()
        _, b = next(it)
        x = b["video"]
        assert isinstance(x, np.ndarray) and x.dtype == np.uint8 and x.shape == (4, 4, 3, 48, 64), (type(x), x.shape)
        assert b["failures"] == 0 and x.std() > 0
        it.close()
        assert "torch" not in sys.modules
        assert "libcuda" not in (open("/proc/self/maps").read() if sys.platform == "linux" else "")
        print("ok")
    """,  # noqa: E501
        CUDA_VISIBLE_DEVICES="",
    )
    assert out.strip().endswith("ok")


@media
def test_video_on_cpu_every_codec(vds):
    # Every row decodes (H.264, HEVC, AV1 4:2:0, H.264 4:4:4 BT.709), whatever the thread count.
    rows = set()
    a = _take(_video(vds, plan=dict(seed=1, shuffle=fb.Shuffle.NONE)), 2)
    b = _take(
        _video(vds, plan=dict(seed=1, shuffle=fb.Shuffle.NONE)).tuned(
            fb.Tuning(video=fb.tuning.Video(cpu_decoders=1))
        ),
        2,
    )
    for x, y in zip(a, b):
        assert x["failures"] == 0 and x["video"].std() > 0
        assert np.array_equal(x["video"], y["video"]) and list(x["start"]) == list(y["start"])
        rows |= set(int(r) for r in x["row"])
        assert x["frame"].shape == (4, 4) and (x["frame"] >= 0).all()
    assert rows == set(range(8))


@media
@pytest.mark.parametrize("ops", [(fb.HFlip(),), (fb.HFlip(), fb.Normalize())])
def test_video_says_which_clips_were_mirrored(vds, ops):
    size = fb.Resize((48, 64))
    rest = ops[1:]
    flips = []
    plain = _video(vds, ops=(size, *rest)).to_numpy()
    mirrored = _video(vds, ops=(size, *ops)).to_numpy()
    assert "flip" not in plain.batch_at(0)
    for step in range(4):
        a, b = plain.batch_at(step), mirrored.batch_at(step)
        for x, y, flip in zip(a["video"], b["video"], b["flip"], strict=True):
            np.testing.assert_allclose(y, x[..., ::-1] if flip else x, atol=1e-5)
        flips += b["flip"].tolist()
    assert len(set(flips)) == 2


def test_video_features_on_cpu(vds):
    # Two video columns, segment units, offsets, padded crops, fit=CONTAIN, aspect buckets, audio.
    plan = fb.Plan(fb.Dataset(vds), global_batch_size=4, seed=1, units=fb.Clips(frames=4))
    two = (
        fb.Pipeline(plan, fb.Video(name="media"), fb.Video("side", name="side"))
        .transform(fb.Resize((48, 64)), columns=["media"])
        .transform(fb.Resize((32, 32)), columns=["side"])
    )
    b = _take(two, 1)[0]
    assert b["media"].shape == (4, 4, 3, 48, 64) and b["side"].shape == (4, 4, 3, 32, 32)
    assert b["side"].std() > 0 and not np.array_equal(b["media"][:, :, :, :32, :32], b["side"])
    b = _take(_video(vds, clips=dict(tile=fb.Tile(1.0))), 1)[0]
    assert b["failures"] == 0 and (np.asarray(b["unit"]) >= 0).all()
    b = _take(_video(vds, clips=dict(frames=3, offsets=[-0.125, 0.0, 0.0625])), 1)[0]
    assert b["video"].shape == (4, 3, 3, 48, 64)
    fr = np.asarray(b["frame"])
    assert ((fr[:, 1] - fr[:, 0] == 2) | (fr[:, 0] == -1)).all() and (
        fr[:, 2] - fr[:, 1] == 1
    ).all()
    b = _take(
        _video(
            vds,
            ops=(
                fb.CropBox("pad"),
                fb.Resize((48, 64), fill=(255, 0, 0)),
            ),
        ),
        1,
    )[0]
    v = b["video"]
    # The pad colour past the frame.
    assert (v[:, :, 0, 0, 0] == 255).all() and (v[:, :, 1:, 0, 0] == 0).all()
    b = _take(_video(vds, ops=(fb.Resize((48, 48), fit=fb.Fit.CONTAIN),)), 2)
    # 128 x 72: bars top and bottom.
    wide = [x["video"][i] for x in b for i in range(4) if x["row"][i] % 2 == 1]
    assert wide and all((w[:, :, :2] == 0).all() and w[:, :, 24].std() > 0 for w in wide)
    bs = _take(
        _video(
            vds,
            plan=dict(
                seed=1, units=fb.Clips(frames=4), batching=fb.Buckets(sizes=[(48, 64), (36, 64)])
            ),
            ops=(),
        ),
        4,
    )
    assert {x["video"].shape[3:] for x in bs} <= {(48, 64), (36, 64)}
    b = _take(_video(vds, clips=dict(fps=8), audio=fb.ClipAudio(rate=8000)), 1)[0]
    assert (
        b["audio"].shape == (4, 1, 4000)
        and b["audio"].dtype == np.float32
        and np.abs(b["audio"]).max() > 0.1
    )


@media
def test_video_to_torch_cpu(vds):
    torch = pytest.importorskip("torch")
    audio = fb.ClipAudio(rate=8000, seconds=0.5)
    ref = _take(_video(vds, plan=dict(seed=1, shuffle=fb.Shuffle.NONE), audio=audio), 1)[0]
    b = _take(
        _video(vds, plan=dict(seed=1, shuffle=fb.Shuffle.NONE), audio=audio).to_torch("cpu"), 1
    )[0]
    assert isinstance(b["video"], torch.Tensor) and b["video"].device.type == "cpu"
    assert np.array_equal(b["video"].numpy(), ref["video"]) and np.array_equal(
        b["audio"].numpy(), ref["audio"]
    )


@media
def test_video_gpu_only_options_raise_on_cpu(vds):
    for kw, msg in [
        (dict(decode=fb.VideoDecode.NVDEC), "decode="),
        (dict(decode=fb.VideoDecode.HYBRID), "decode="),
    ]:
        with pytest.raises(RuntimeError, match=msg):
            _take(_video(vds, **kw), 1)
    with pytest.raises(RuntimeError, match="gpu_pool_mb"):
        _take(
            _video(vds, ops=(fb.Resize((32, 32)),)).to_numpy(
                tuning=fb.Tuning(video=fb.tuning.Video(gpu_pool_mb=64))
            ),
            1,
        )
    with pytest.raises(RuntimeError, match="NVDEC sessions"):
        _forebay.VideoLane(vds, 4, 4, device=None, sessions=1)


@media
@gpu
def test_video_cpu_vs_gpu(vds):
    # The CPU lane uses the GPU kernel's maths: at most one level apart on a few pixels (fused
    # multiply-adds), with the same CPU decoder or with NVDEC (H.264 decodes bit-exactly).
    kw = dict(
        plan=dict(seed=1, shuffle=fb.Shuffle.NONE),
        ops=(fb.CropBox("box", jitter=(0.1, 0.05)), fb.Resize((48, 64))),
    )
    cpu = _take(_video(vds, **kw), 2)
    dev = _take(_video(vds, decode=fb.VideoDecode.CPU, **kw).to_numpy(0), 2)
    d = np.concatenate(
        [
            np.abs(a["video"].astype(np.int16) - b["video"].astype(np.int16)).ravel()
            for a, b in zip(cpu, dev)
        ]
    )
    print(f"video cpu vs gpu convert: max {d.max()} differing {100 * (d > 0).mean():.4f}%")
    assert d.max() <= 1 and (d > 0).mean() < 1e-3
    for a, b in zip(cpu, dev):
        assert list(a["row"]) == list(b["row"]) and np.array_equal(a["frame"], b["frame"])
        assert np.allclose(a["start"], b["start"]) and np.allclose(
            a["crop"], b["crop"], equal_nan=True
        )
    h264 = dict(seed=1, shuffle=fb.Shuffle.NONE)
    cpu = _take(_video(vds, batch=2, plan=h264), 1)[0]
    nv = _take(_video(vds, batch=2, plan=h264).to_numpy(0), 1)[0]
    assert list(cpu["row"]) == [0, 1] and nv["failures"] == 0
    d = np.abs(cpu["video"].astype(np.int16) - nv["video"].astype(np.int16))
    print(f"video cpu vs nvdec (h264): max {d.max()} differing {100 * (d > 0).mean():.4f}%")
    assert d.max() <= 1 and (d > 0).mean() < 1e-3


# The audio lane: decoded on CPU threads either way; on the CPU the batch is in host memory.


@pytest.fixture(scope="module")
def ads(tmp_path_factory):
    """12 FLAC sines of 0.5 to 3 s (16 kHz mono, a few stereo 22.05 kHz) with a duration column."""
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")

    d = tmp_path_factory.mktemp("audio")
    paths, durs = [], []
    for i in range(12):
        dur = 0.5 + (i % 6) * 0.5
        p = str(d / f"{i:02d}.flac")
        if i % 4 == 3:
            _ffmpeg(
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={150 * (i + 1)}:duration={dur}:sample_rate=22050",
                "-ac",
                "2",
                p,
            )
        else:
            _ffmpeg(
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={150 * (i + 1)}:duration={dur}:sample_rate=16000",
                p,
            )
        paths.append(p)
        durs.append(dur)
    out = str(d / "ds")
    fb.index.table(
        out,
        {"audio": paths, "duration": durs, "label": [i % 3 for i in range(12)]},
        file_columns={"audio": fb.index.File()},
    )
    return out


def _audio(ads, batch=4, seconds=None, buckets=None, **kw):
    """The audio pipeline: `seconds` the Spans' length (whole rows without), `buckets` duration
    buckets, `kw` the Audio's options."""
    plan = fb.Plan(
        fb.Dataset(ads),
        global_batch_size=batch,
        seed=2,
        units=fb.Spans(seconds=seconds),
        batching=None if buckets is None else fb.Buckets(seconds=buckets),
    )
    return fb.Pipeline(plan, fb.Audio(**kw))


_AUDIO = {
    "whole": dict(),
    "window": dict(seconds=1.0),
    "stereo": dict(mono=False, rate=8000),
    "buckets": dict(buckets=(1.0, 2.0)),
}


@pytest.mark.parametrize("mode", list(_AUDIO))
def test_audio_on_cpu(ads, mode):
    bs = _take(_audio(ads, **_AUDIO[mode]), 3)
    for b in bs:
        a, n = b["audio"], b["length"]
        assert isinstance(a, np.ndarray) and a.dtype == np.float32 and b["failures"] == 0
        assert (
            a.ndim == (3 if mode == "stereo" else 2) and a.shape[0] == 4 and a.shape[-1] == n.max()
        )
        for i in range(4):
            # Zero-padded.
            assert np.abs(a[i, ..., : n[i]]).max() > 0.05 and not a[i, ..., n[i] :].any()
    if mode == "window":
        assert all(b["audio"].shape[-1] == 16000 and (b["length"] <= 16000).all() for b in bs)


def test_audio_default_no_cuda(ads):
    out = _run(
        f"""
        import sys
        import numpy as np
        import forebay as fb
        p = fb.Pipeline(fb.Plan(fb.Dataset({ads!r}), global_batch_size=4, seed=2), fb.Audio())
        it = p.steps()
        for _ in range(5):
            _, b = next(it)
            assert isinstance(b["audio"], np.ndarray) and b["audio"].dtype == np.float32
        it.close()
        assert "torch" not in sys.modules and "libcuda" not in (open("/proc/self/maps").read() if sys.platform == "linux" else "")
        print("ok")
    """,  # noqa: E501
        CUDA_VISIBLE_DEVICES="",
    )
    assert out.strip().endswith("ok")


def test_audio_to_torch_and_dlpack_cpu(ads):
    torch = pytest.importorskip("torch")
    ref = _take(_audio(ads, mono=False), 2)
    t = _take(_audio(ads, mono=False).to_torch("cpu"), 2)
    d = _take(_audio(ads).to_dlpack(None), 1)[0]
    for r, b in zip(ref, t):
        assert b["audio"].device.type == "cpu" and np.array_equal(b["audio"].numpy(), r["audio"])
    assert isinstance(d["audio"], _forebay.HostTensor) and d["audio"].ndim == 2


@gpu
@pytest.mark.parametrize("mode", list(_AUDIO))
def test_audio_cpu_equals_gpu(ads, mode):
    # The same CPU decode + resample: the CPU batch is the GPU batch, bit for bit.
    cpu = _take(_audio(ads, **_AUDIO[mode]), 3)
    dev = _take(_audio(ads, **_AUDIO[mode]).to_numpy(0), 3)
    for a, b in zip(cpu, dev):
        assert np.array_equal(a["audio"], b["audio"]) and np.array_equal(a["length"], b["length"])
        assert list(a["row"]) == list(b["row"])


# The tensor lane: items read straight into host batch buffers.


@pytest.fixture(scope="module")
def tds(tmp_path_factory):
    """40 rows: float32 [4, 3], bfloat16 [8] and a ragged int32 [<= 5, 2] tensor column (raw bytes).

    Also a float `state` of 10 * row and its `episode` (row // 10)."""

    d = tmp_path_factory.mktemp("tensors")
    cols: dict[str, list[str]] = {"f": [], "h": [], "r": []}
    for i in range(40):
        f = np.arange(12, dtype=np.float32).reshape(4, 3) + 100 * i
        # bfloat16 bits.
        h = ((np.arange(8, dtype=np.float32) + i).view(np.uint32) >> 16).astype(np.uint16)
        r = np.full((1 + i % 5, 2), i, np.int32)
        for k, a in (("f", f), ("h", h), ("r", r)):
            p = d / f"{k}{i:02d}.bin"
            p.write_bytes(a.tobytes())
            cols[k].append(str(p))
    out = str(d / "ds")
    fb.index.table(
        out,
        {
            **cols,
            "label": list(range(40)),
            "state": [10.0 * i for i in range(40)],
            "episode": [i // 10 for i in range(40)],
        },
        file_columns={k: fb.index.File() for k in cols},
    )
    return out


def _tensors(tds, h=fb.DType.UINT16, **kw):
    """The tensor columns; `h` holds bfloat16 bits, read as uint16 (NumPy has no bfloat16)."""
    return fb.Pipeline(
        fb.Plan(fb.Dataset(tds), global_batch_size=8, seed=5, **kw),
        fb.Tensor("f", dtype=fb.DType.FLOAT32, shape=(4, 3)),
        fb.Tensor("h", dtype=h, shape=(8,)),
        fb.Tensor("r", dtype=fb.DType.INT32, shape=(None, 2), pad=5),
    )


def _check_tensors(b):
    rows = np.asarray(b["row"])
    f, h, r = b["f"], b["h"], b["r"]
    assert isinstance(f, np.ndarray) and f.shape == (8, 4, 3) and f.dtype == np.float32
    assert np.array_equal(
        f, np.arange(12, dtype=np.float32).reshape(1, 4, 3) + 100 * rows[:, None, None]
    )
    assert h.shape == (8, 8) and h.dtype == np.uint16
    want = (np.arange(8, dtype=np.float32)[None] + rows[:, None]).astype(np.float32)
    assert np.array_equal(h, (want.view(np.uint32) >> 16).astype(np.uint16))
    assert r.shape == (8, 5, 2) and r.dtype == np.int32 and np.array_equal(b["r_len"], 1 + rows % 5)
    for i, row in enumerate(rows):
        n = 1 + row % 5
        assert (r[i, :n] == row).all() and not r[i, n:].any()


@pytest.mark.parametrize("window", [None, fb.StorageWindow(reuse=2, block_mb=1)])
def test_tensor_lane_on_cpu(tds, window):
    bs = _take(_tensors(tds, shuffle=window or fb.Shuffle.GLOBAL), 6)
    for b in bs:
        assert b["failures"] == 0
        _check_tensors(b)


def test_tensor_lane_on_cpu_failed_reads_are_replaced(tmp_path):
    """Items read straight into reused host batch slots.

    An item whose file is short or missing is replaced, whole, by another row of its batch and
    counted, and every slot holds exactly the row it names."""
    paths = []
    for i in range(16):
        p = tmp_path / f"t{i:02d}.bin"
        np.full((256, 1024), i + 1, np.float32).tofile(p)
        paths.append(str(p))
    # Of the four 256 KiB parts of a 1 MiB item, two are there.
    os.truncate(paths[3], (1 << 20) // 2 + 100)
    fb.index.table(
        str(tmp_path / "ds"),
        {"t": paths, "label": list(range(16))},
        file_columns={"t": fb.index.File()},
    )
    os.remove(paths[5])
    tuning = fb.Tuning(io=fb.tuning.IO(part_mb=0.25))
    pipe = fb.Pipeline(
        fb.Plan(fb.Dataset(str(tmp_path / "ds")), global_batch_size=4, seed=1),
        fb.Tensor("t", dtype=fb.DType.FLOAT32, shape=(256, 1024)),
    ).to_numpy(tuning=tuning, max_failures=100)
    failed = 0
    it = pipe.steps()
    # Each batch checked and released, so its slots are refilled by later batches.
    for _ in range(8):
        _, b = next(it)
        rows = np.asarray(b["row"])
        assert not np.isin(rows, [3, 5]).any()
        for t, row in zip(b["t"], rows):
            assert (t == row + 1).all(), row
        failed += b["failures"]
        del b
    it.close()
    # Two epochs of 16 rows.
    assert failed == 4


def test_tensor_lane_no_cuda_and_torch_cpu(tds):
    torch = pytest.importorskip("torch")
    out = _run(
        f"""
        import sys
        import numpy as np
        import forebay as fb
        p = fb.Pipeline(fb.Plan(fb.Dataset({tds!r}), global_batch_size=8, seed=5),
                        fb.Tensor("f", dtype=fb.DType.FLOAT32, shape=(4, 3)))
        it = p.steps()
        for _ in range(8):
            _, b = next(it)
            assert isinstance(b["f"], np.ndarray) and b["f"].shape == (8, 4, 3)
        it.close()
        assert "torch" not in sys.modules and "libcuda" not in (open("/proc/self/maps").read() if sys.platform == "linux" else "")
        print("ok")
    """,  # noqa: E501
        CUDA_VISIBLE_DEVICES="",
    )
    assert out.strip().endswith("ok")
    b = _take(_tensors(tds, h=fb.DType.BFLOAT16).to_torch("cpu"), 1)[0]
    assert (
        b["h"].dtype == torch.bfloat16
        and b["h"].device.type == "cpu"
        and b["f"].device.type == "cpu"
    )


def test_tensor_lane_bfloat16_numpy_raises(tds):
    with pytest.raises(TypeError, match="NumPy has no bfloat16"):
        _tensors(tds, h=fb.DType.BFLOAT16).steps().__next__()


@gpu
def test_tensor_lane_cpu_equals_gpu(tds):
    cpu = _take(_tensors(tds), 4)
    dev = _take(_tensors(tds).to_numpy(0), 4)
    for a, b in zip(cpu, dev):
        for k in ("f", "h", "r", "r_len"):
            assert np.array_equal(a[k].view(np.uint8), b[k].view(np.uint8)), k
        assert list(a["row"]) == list(b["row"])


# The patch lane (3D volumes): CPU workers decompress chunks into the host batch itself.


@pytest.fixture(scope="module")
def vols(tmp_path_factory):
    """4 int16 volumes (chunks of 16) with two label classes, via forebay.ingest.volumes."""
    rng = np.random.default_rng(0)
    cases = []
    for i in range(4):
        img = rng.integers(-1000, 1000, (40, 44, 36)).astype(np.int16)
        lab = np.zeros(img.shape, np.uint8)
        lab[10:20, 5:30, 3:9] = 1
        lab[30:33, 30:40, 20:30] = 2
        cases.append((img, lab, f"case{i}"))
    uri = str(tmp_path_factory.mktemp("vols") / "vols")
    fb.ingest.volumes(uri, cases, chunk=16)
    return uri, cases


def _patches(uri, **kw):
    """Two boxes of (24, 20, 16) per volume, half centred on the label's foreground.

    `kw` are the image's options."""
    plan = fb.Plan(
        fb.Dataset(uri),
        global_batch_size=4,
        seed=3,
        units=fb.Patches((24, 20, 16), per_row=2, at=fb.Foreground("label", fraction=0.5)),
    )
    return fb.Pipeline(
        plan,
        fb.Tensor("image", role=fb.Role.IMAGE, **kw),
        fb.Tensor("label", role=fb.Role.MASK, belongs_to="image"),
    )


def test_patches_on_cpu_match_the_volumes(vols):
    uri, cases = vols
    bs = _take(_patches(uri), 4)
    for b in bs:
        img, lab = b["image"], b["label"]
        assert (
            isinstance(img, np.ndarray)
            and img.shape == (4, 1, 24, 20, 16)
            and img.dtype == np.int16
        )
        assert lab.shape == (4, 1, 24, 20, 16) and lab.dtype == np.uint8 and b["failures"] == 0
        for i, (r, s) in enumerate(zip(np.asarray(b["row"]), np.asarray(b["start"]))):
            vi, vl = cases[r][0], cases[r][1]
            sl = tuple(slice(int(s[k]), int(s[k]) + n) for k, n in enumerate((24, 20, 16)))
            assert np.array_equal(img[i, 0], vi[sl]) and np.array_equal(lab[i, 0], vl[sl])
            assert vl[tuple(b["center"][i])] == b["class"][i]
    # intensity= on NumPy (MONAI ScaleIntensityRange, clipped).
    x = _take(_patches(uri, intensity=(-500.0, 500.0, 0.0, 1.0)), 1)[0]["image"]
    assert x.dtype == np.float32 and x.min() >= 0.0 and x.max() <= 1.0 and 0.0 < x.mean() < 1.0
    with pytest.raises(RuntimeError, match="decompress=forebay.On.GPU"):
        _take(_patches(uri, decompress=fb.On.GPU), 1)


def test_patches_no_cuda(vols):
    uri, _ = vols
    out = _run(
        f"""
        import sys
        import numpy as np
        import forebay as fb
        plan = fb.Plan(fb.Dataset({uri!r}), global_batch_size=4, seed=3,
                       units=fb.Patches((24, 20, 16), per_row=2, at=fb.Foreground("label", fraction=0.5)))
        p = fb.Pipeline(plan, fb.Tensor("image", role=fb.Role.IMAGE, intensity=(-500.0, 500.0, 0.0, 1.0)),
                        fb.Tensor("label", role=fb.Role.MASK, belongs_to="image"))
        it = p.steps()
        for _ in range(4):
            _, b = next(it)
            assert isinstance(b["image"], np.ndarray) and b["image"].dtype == np.float32
        it.close()
        assert "torch" not in sys.modules and "libcuda" not in (open("/proc/self/maps").read() if sys.platform == "linux" else "")
        print("ok")
    """,  # noqa: E501
        CUDA_VISIBLE_DEVICES="",
    )
    assert out.strip().endswith("ok")


@gpu
@pytest.mark.parametrize("decompress", [fb.On.CPU, fb.On.AUTO])
def test_patches_cpu_equals_gpu(vols, decompress):
    uri, _ = vols
    torch = pytest.importorskip("torch")
    cpu = _take(_patches(uri), 3)
    dev = _take(_patches(uri, decompress=decompress).to_torch("cuda:0"), 3)
    for a, b in zip(cpu, dev):
        assert np.array_equal(a["image"], b["image"].cpu().numpy()) and np.array_equal(
            a["label"], b["label"].cpu().numpy()
        )
        assert list(a["row"]) == list(b["row"]) and np.array_equal(a["start"], b["start"])
    f = _take(_patches(uri, intensity=(-500.0, 500.0, 0.0, 1.0)), 1)[0]["image"]
    g = _take(_patches(uri, intensity=(-500.0, 500.0, 0.0, 1.0)).to_torch("cuda:0"), 1)[0]["image"]
    assert np.allclose(f, g.cpu().numpy(), atol=1e-6) and torch.is_floating_point(g)


@pytest.mark.parametrize("clip", [True, False])
@pytest.mark.parametrize("where", ["cpu", "gpu", "gpu-decompress"])
def test_patches_intensity_is_the_mapped_stored_batch(vols, where, clip):
    """intensity= maps the stored values in the lane (a kernel on the GPU, Rust on the CPU).

    The batch is the stored one through (v - a_min) / (a_max - a_min) * (b_max - b_min) + b_min,
    clipped or not."""
    uri, _ = vols
    if where != "cpu":
        if os.environ.get("FOREBAY_GPU_TESTS") != "1":
            pytest.skip("FOREBAY_GPU_TESTS=1")
        pytest.importorskip("torch")
    # A decreasing output range: clipped to [-1, 1].
    spec = (-500.0, 500.0, 1.0, -1.0, clip)
    kw = {"decompress": fb.On.GPU if where == "gpu-decompress" else fb.On.CPU}
    if where == "gpu-decompress" and _forebay_nvcomp() is None:
        pytest.skip("nvCOMP")

    def take(p):
        p = p.to_torch("cuda:0") if where != "cpu" else p
        return [
            np.asarray(b["image"].cpu() if hasattr(b["image"], "cpu") else b["image"])
            for b in _take(p, 2)
        ]

    stored = take(_patches(uri, **kw))
    mapped = take(_patches(uri, intensity=spec, **kw))
    for s_, m in zip(stored, mapped):
        want = (s_.astype(np.float32) - np.float32(-500.0)) * np.float32(
            -2.0 / 1000.0
        ) + np.float32(1.0)
        if clip:
            want = np.clip(want, -1.0, 1.0)
        assert m.dtype == np.float32 and m.shape == s_.shape
        assert np.allclose(m, want, rtol=0, atol=1e-6)
        assert (m.min() >= -1.0 and m.max() <= 1.0) if clip else (m.min() < -1.0 or m.max() > 1.0)


def _forebay_nvcomp():
    from forebay import _nvcomp_path

    return _nvcomp_path()


# Fields(rows=RowOffsets) follows the batch's array library: NumPy on the CPU path, no torch.


def test_offsets_on_cpu_numpy_without_torch(tds):
    out = _run(
        f"""
        import sys
        import numpy as np
        import forebay as fb
        p = fb.Pipeline(fb.Plan(fb.Dataset({tds!r}), global_batch_size=8, seed=5),
                        fb.Tensor("f", dtype=fb.DType.FLOAT32, shape=(4, 3)),
                        fb.Fields("state", rows=fb.RowOffsets([-2, 0, 3], group="episode")))
        it = p.steps()
        for _ in range(5):
            _, b = next(it)
            s, pad, rows = b["state"], b["state_is_pad"], np.asarray(b["row"])
            assert isinstance(s, np.ndarray) and s.shape == (8, 3) and pad.dtype == np.bool_
            q = rows[:, None] + np.array([-2, 0, 3])
            lo, hi = (rows // 10 * 10)[:, None], (rows // 10 * 10 + 10)[:, None]
            assert np.array_equal(pad, (q < lo) | (q >= hi))
            assert np.array_equal(s, np.clip(q, lo, hi - 1) * 10.0)
        it.close()
        assert "torch" not in sys.modules and "libcuda" not in (open("/proc/self/maps").read() if sys.platform == "linux" else "")
        print("ok")
    """,  # noqa: E501
        CUDA_VISIBLE_DEVICES="",
    )
    assert out.strip().endswith("ok")


def test_offsets_follow_the_library(tds):
    torch = pytest.importorskip("torch")
    p = fb.Pipeline(
        fb.Plan(fb.Dataset(tds), global_batch_size=8, seed=5),
        fb.Tensor("f", dtype=fb.DType.FLOAT32, shape=(4, 3)),
        fb.Fields("state", rows=fb.RowOffsets([-1, 1], group="episode")),
    )
    b = _take(p.to_torch("cpu"), 1)[0]
    assert isinstance(b["state"], torch.Tensor) and b["state"].device.type == "cpu"
    ref = _take(p, 1)[0]
    assert np.array_equal(b["state"].numpy(), ref["state"]) and np.array_equal(
        b["state_is_pad"].numpy(), ref["state_is_pad"]
    )
    if os.environ.get("FOREBAY_GPU_TESTS") == "1":
        g = _take(p.to_torch("cuda:0"), 1)[0]
        assert g["state"].is_cuda and np.array_equal(g["state"].cpu().numpy(), ref["state"])


# explain() on the CPU path.


def _explain(p, n=6):
    it = p.steps()
    for _ in range(n):
        next(it)
    r = p.explain()
    it.close()
    return r


@media
def test_explain_reports_the_cpu_path(vds, ads, tds):
    for p, gpu_path in [
        (_video(vds), "NVDEC"),
        (_audio(ads), "uploaded"),
        (_tensors(tds), "device memory"),
    ]:
        r = _explain(p)
        f = [x for x in r.findings if x.title == "This pipeline runs on the CPU"]
        assert len(f) == 1 and gpu_path in f[0].why and 'to_torch("cuda")' in f[0].do, str(r)
        assert any(s.startswith("device: the CPU") for s in r.summary)
        assert "This pipeline runs on the CPU" in str(r) and r.as_dict()["findings"]


def test_patch_chunk_pool_changes_nothing_but_hits(vols):
    uri, _ = vols
    pooled = fb.Tuning(pools=fb.tuning.Pools(decoded_pool_mb=1))
    # The tuned pipeline's view: its pool.
    pv = _patches(uri).tuned(pooled).view(steps=6)
    assert int(np.asarray(pv.steps["pool_hits"]).sum()) > 0
    for a, b in zip(_take(_patches(uri), 6), _take(_patches(uri).tuned(pooled), 6)):
        np.testing.assert_array_equal(a["image"], b["image"])
