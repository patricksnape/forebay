"""The CPU path: the image lane producing batches with no GPU (to_numpy(), to_torch("cpu"),
to_dlpack(None), or no to_*() call). These tests need no GPU and pass with CUDA_VISIBLE_DEVICES="";
the comparisons against the GPU lane need FOREBAY_GPU_TESTS=1."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import forebay as fb
from forebay import _forebay

pytestmark = pytest.mark.skipif(
    not hasattr(_forebay, "ImageLane"), reason="needs forebay's engine (cuda build)"
)
gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1",
    reason="needs FOREBAY_GPU_TESTS=1 (compares with the GPU lane)",
)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    from PIL import Image

    tmp = tmp_path_factory.mktemp("cpu")
    rng = np.random.default_rng(0)
    for c in ("a", "b"):
        d = tmp / "img" / c
        d.mkdir(parents=True)
        for i in range(24):
            h, w = (int(v) for v in rng.integers(80, 200, 2))
            y, x = np.mgrid[0:h, 0:w]
            a = np.stack([(x * 255 // w), (y * 255 // h), ((x * y + 37 * i) % 256)], -1).astype(
                np.uint8
            )
            Image.fromarray(a).save(d / f"{i:03d}.jpg", quality=90)
    out = str(tmp / "ds")
    os.makedirs(out)
    fb.index.files(out, str(tmp / "img" / "**" / "*.jpg"), fields_from_path=fb.index.PARENT)
    return out


def _pipe(root, batch=8, ops=(fb.RandomResizedCrop(48), fb.HFlip()), **kw):
    return fb.Pipeline(
        fb.Plan(fb.Dataset(root), global_batch_size=batch, seed=3),
        fb.Image(**kw),
        fb.Fields("label"),
    ).transform(*ops)


def _take(p, n=3):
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


def test_default_is_host_numpy_without_cuda_or_torch(root):
    # No to_*() call: host NumPy batches; neither torch nor libcuda is loaded (even with no GPU).
    out = _run(
        f"""
        import sys
        import numpy as np
        import forebay as fb
        p = fb.Pipeline(fb.Plan(fb.Dataset({root!r}), global_batch_size=8, seed=3), fb.Image(), fb.Fields("label")).transform(fb.RandomResizedCrop(48), fb.HFlip())
        it = p.steps()
        _, b = next(it)
        x = b["image"]
        assert isinstance(x, np.ndarray) and x.dtype == np.uint8 and x.shape == (8, 3, 48, 48), (type(x), x.shape)
        assert isinstance(b["label"], np.ndarray) and b["label"].dtype == np.int64
        assert x.std() > 0
        it.close()
        assert "torch" not in sys.modules
        assert "libcuda" not in (open("/proc/self/maps").read() if sys.platform == "linux" else "")
        print("ok")
    """,  # noqa: E501
        CUDA_VISIBLE_DEVICES="",
    )
    assert out.strip().endswith("ok")


def test_to_numpy_none_matches_default_and_is_deterministic(root):
    a = _take(_pipe(root))
    b = _take(_pipe(root).to_numpy())
    c = _take(_pipe(root).to_numpy(None, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2))))
    for x, y, z in zip(a, b, c):
        assert np.array_equal(x["image"], y["image"]) and np.array_equal(x["image"], z["image"])
        assert np.array_equal(x["label"], y["label"]) and list(x["row"]) == list(z["row"])
        assert x["image"].flags.writeable and x["image"].flags.c_contiguous


def test_many_batches_recycle_memory(root):
    # More batches than staging regions: each is reused once its arrays are gone, not while viewed.
    it = _pipe(root, batch=4).to_numpy().steps()
    _, first = next(it)
    kept = first["image"]
    want = kept.copy()
    n = 0
    for _, b in it:
        n += 1
        if n == 40:
            break
    it.close()
    assert np.array_equal(kept, want)


def test_to_torch_cpu(root):
    torch = pytest.importorskip("torch")
    ref = _take(_pipe(root))
    got = _take(_pipe(root).to_torch("cpu", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2))))
    for r, g in zip(ref, got):
        x = g["image"]
        assert isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype == torch.uint8
        assert np.array_equal(x.numpy(), r["image"])
        assert g["label"].device.type == "cpu" and np.array_equal(g["label"].numpy(), r["label"])
    got = _take(_pipe(root).to_torch(torch.device("cpu")), 1)
    assert got[0]["image"].device.type == "cpu"
    # .map stages run inline on the CPU tensors.
    m = _take(
        _pipe(root).map(lambda b: {**b, "image": b["image"].float() / 255}).to_torch("cpu"), 1
    )
    assert m[0]["image"].dtype == torch.float32 and float(m[0]["image"].max()) <= 1.0


def test_host_tensor_dlpack_and_buffer(root):
    torch = pytest.importorskip("torch")
    ref = _take(_pipe(root), 3)
    it = _pipe(root).to_dlpack(None).steps()
    bs = [next(it)[1] for _ in range(3)]
    t = bs[0]["image"]
    assert isinstance(t, _forebay.HostTensor)
    assert t.shape == [8, 3, 48, 48] and t.dtype == "uint8" and t.strides is None and t.device == -1
    assert t.ndim == 4 and t.nbytes == 8 * 3 * 48 * 48 and t.__dlpack_device__() == (1, 0)
    assert "HostTensor(uint8 [8, 3, 48, 48] on cpu)" == repr(t)
    # Buffer protocol: zero-copy, writable, every view shares the memory.
    v1, v2 = np.asarray(t), np.asarray(t)
    assert (
        v1.shape == (8, 3, 48, 48)
        and np.shares_memory(v1, v2)
        and np.array_equal(v1, ref[0]["image"])
    )
    assert memoryview(t).nbytes == t.nbytes
    # Not handed over while a view is alive.
    with pytest.raises(RuntimeError, match="view"):
        t.__dlpack__()
    del v1, v2
    a = torch.from_dlpack(t)
    assert np.array_equal(a.numpy(), ref[0]["image"])
    with pytest.raises(RuntimeError, match="already exported"):
        t.__dlpack__()
    with pytest.raises(BufferError, match="already exported"):
        memoryview(t)
    with pytest.raises(RuntimeError, match="already exported"):
        # Not a silent 0-d object array.
        np.asarray(t)
    n = np.from_dlpack(bs[1]["image"])
    assert np.array_equal(n, ref[1]["image"])
    t2 = bs[2]["image"]
    with pytest.raises(ValueError, match="bytes"):
        t2.reinterpret("float32", [7])
    with pytest.raises(ValueError, match="stream"):
        t2.__dlpack__(stream=1)
    w = t2.reinterpret("int32", [8, 3 * 48 * 48 // 4])
    host = np.empty(w.nbytes, np.uint8)
    w.copy_to_host(host)
    assert np.array_equal(host, ref[2]["image"].reshape(-1))
    it.close()


def test_gpu_only_options_raise_on_cpu(root):
    cases = [
        (dict(resize_on=fb.ResizeOn.GPU), "resize_on=forebay.ResizeOn.GPU"),
        (dict(jpeg=fb.Jpeg.GPU), "jpeg="),
        (dict(jpeg=fb.Jpeg.HARDWARE), "jpeg="),
        (
            dict(format=fb.ImageFormat.FBZC, decompress=fb.Decompress.GPU),
            "decompress=forebay.Decompress.GPU",
        ),
    ]
    for kw, msg in cases:
        with pytest.raises(RuntimeError, match=msg):
            _take(_pipe(root, **kw), 1)
    plan = fb.Plan(fb.Dataset(root), global_batch_size=8, seed=3, window=fb.StorageWindow())
    with pytest.raises(RuntimeError, match="gpu_pool_mb"):
        _take(
            fb.Pipeline(plan, fb.Image())
            .transform(fb.RandomResizedCrop(48), fb.HFlip())
            .tuned(fb.Tuning(image=fb.tuning.Image(gpu_pool_mb=4096))),
            1,
        )
    # The engine rejects them too (named), never falls back.
    with pytest.raises(RuntimeError, match='resize="gpu"'):
        _forebay.ImageLane(root, 8, (48, 48), device=None, resize="gpu")


def test_gpu_stages_and_other_lanes_raise_on_cpu(root):
    p = _pipe(root)
    # User Triton kernels.
    stages = [(p.kernel(*fb.mixup.kernels(fb.Mixup(num_classes=2))), "KernelStage")]
    for q, name in stages:
        with pytest.raises(RuntimeError, match=f"{name} stage runs on a CUDA device only"):
            _take(q, 1)
        with pytest.raises(RuntimeError, match=f"{name} stage"):
            _take(q.to_torch("cpu"), 1)
    with pytest.raises(RuntimeError, match="to_jax delivers to a CUDA device"):
        fb._arrays.adapter("jax", None)
    with pytest.raises(ValueError, match="list of CUDA devices"):
        p.to_torch(["cuda:0", "cpu"])


def test_cuda_device_without_gpu_raises(root):
    # Asking for a GPU where none is visible is an error, not a silent CPU fallback or a panic.
    out = _run(
        f"""
        import forebay as fb
        p = fb.Pipeline(fb.Plan(fb.Dataset({root!r}), global_batch_size=8, seed=3), fb.Image(), fb.Fields("label")).transform(fb.RandomResizedCrop(48), fb.HFlip()).to_dlpack(0)
        try:
            next(p.steps())
        except RuntimeError as e:
            print("RuntimeError", e)
    """,  # noqa: E501
        CUDA_VISIBLE_DEVICES="",
    )
    assert "RuntimeError" in out


@pytest.mark.parametrize("filt", [fb.Interpolation.BILINEAR, fb.Interpolation.NEAREST])
@pytest.mark.parametrize("size", [96, 32], ids=["mild", "strong"])
@pytest.mark.parametrize("op", ["random", "centre"])
def test_a_jpeg_crops_as_its_decoded_pixels_do(tmp_path, op, size, filt):
    """A crop of a JPEG, of which only a region is decoded, equals the crop of a PNG of the whole
    decoded image, in the outer two pixels as inside (test_item_crops.py covers the GPU lane)."""
    from PIL import Image

    rng = np.random.default_rng(6)
    rows = {"jpg": [], "png": []}
    for i in range(8):
        h, w = int(rng.integers(180, 240)), int(rng.integers(250, 300))
        blocks = rng.normal(128, 60, (h // 4 + 1, w // 4 + 1, 3))
        a = np.clip(np.kron(blocks, np.ones((4, 4, 1)))[:h, :w], 0, 255).astype(np.uint8)
        jpg, png = tmp_path / f"{i}.jpg", tmp_path / f"{i}.png"
        Image.fromarray(a).save(jpg, quality=95, subsampling="4:2:0" if i % 2 else "4:4:4")
        Image.open(jpg).convert("RGB").save(png)
        for kind, p in (("jpg", jpg), ("png", png)):
            rows[kind].append({"image": str(p), "label": i, "width": w, "height": h})
    if op == "random":
        ops = (fb.RandomResizedCrop(size, scale=(0.2, 0.9), interpolation=filt),)
    else:  # (a crop that touches the image's top and bottom)
        ops = (fb.Resize(size, interpolation=filt), fb.CenterCrop(size))
    got = {}
    for kind, r in rows.items():
        out = str(tmp_path / kind)
        fb.index.table(out, r, file_columns={"image": fb.index.File()})
        it = _pipe(out, ops=ops, dct_scaling=False).to_numpy(max_failures=0).steps()
        _, b = next(it)
        got[kind] = b["image"].astype(int), b["crop"].copy()
        it.close()
    np.testing.assert_array_equal(got["jpg"][1], got["png"][1])
    off = np.abs(got["jpg"][0] - got["png"][0])
    inside = off[..., 2:-2, 2:-2].max()
    off[..., 2:-2, 2:-2] = 0
    assert off.max() <= 1 and inside <= 1, (off.max(), inside)


def test_documented_cpu_examples(tmp_path):
    snippets = Path(__file__).resolve().parents[2] / "docs" / "snippets"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for name, expected in (
        ("make_toy_images", ""),
        ("first_pipeline", "0 (64, 3, 224, 224) float32 (64,) int64"),
        ("tensors", "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]"),
    ):
        result = subprocess.run(
            [sys.executable, str(snippets / f"{name}.py")],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.stdout.strip() == expected


def test_cpu_normalize_map(tmp_path):
    # A user-defined NumPy transform on the CPU image lane.
    snip = os.path.join(
        os.path.dirname(__file__), "..", "..", "docs", "snippets", "make_toy_images.py"
    )
    subprocess.run([sys.executable, os.path.abspath(snip)], cwd=tmp_path, check=True, timeout=300)
    out = _run(
        f"""
        import os
        import numpy as np
        import forebay as fb
        os.chdir({str(tmp_path)!r})
        fb.index.files("data/ds", "data/images/**/*.jpg", fields_from_path=fb.index.PARENT)
        plan = fb.Plan(fb.Dataset("data/ds"), global_batch_size=64, seed=0)
        mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None] * 255
        std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None] * 255
        pipe = (fb.Pipeline(plan, fb.Image(), fb.Fields("label"))
                .transform(fb.RandomResizedCrop(224), fb.HFlip())
                .map(lambda b: {{**b, "image": (b["image"] - mean) / std}})
                .to_numpy())
        for step, batch in pipe.steps():
            x, y = batch["image"], batch["label"]
            print(step, x.shape, x.dtype, y.shape, y.dtype)
            assert x.shape == (64, 3, 224, 224) and x.dtype == np.float32 and y.shape == (64,)
            if step == 2:
                break
        print("ok")
    """,
        CUDA_VISIBLE_DEVICES="",
    )
    assert out.strip().endswith("ok")


@gpu
@pytest.mark.parametrize(
    "ops",
    [
        (fb.RandomResizedCrop(48), fb.HFlip()),
        (fb.Resize(56), fb.CenterCrop(48)),
        (fb.RandomResizedCrop(48, interpolation=fb.Interpolation.BICUBIC), fb.HFlip()),
    ],
)
def test_cpu_lane_equals_gpu_lane_cpu_resize(root, ops):
    # Same CPU decode and resize on both lanes: bit-identical batches (the GPU lane only uploads).
    cpu = _take(_pipe(root, ops=ops), 4)
    dev = _take(_pipe(root, ops=ops, resize_on=fb.ResizeOn.CPU).to_numpy(0), 4)
    for a, b in zip(cpu, dev):
        assert np.array_equal(a["image"], b["image"])
        assert np.array_equal(a["label"], b["label"]) and list(a["row"]) == list(b["row"])
        assert np.array_equal(a["crop"], b["crop"], equal_nan=True)


@gpu
def test_cpu_lane_close_to_gpu_resize(root):
    # The GPU crop_resize kernel (footprint bilinear) differs from the CPU's antialiased
    # convolution: pixels within a few levels (RTX 2060 SUPER: mean 0.81, p99 6, max 30).
    cpu = np.concatenate([b["image"] for b in _take(_pipe(root), 4)]).astype(np.int16)
    dev = np.concatenate([b["image"] for b in _take(_pipe(root).to_numpy(0), 4)]).astype(np.int16)
    d = np.abs(cpu - dev)
    print(f"cpu vs gpu resize: mean {d.mean():.3f} p99 {np.percentile(d, 99):.1f} max {d.max()}")
    assert d.mean() < 2.0 and np.percentile(d, 99) <= 12


# Image-lane options on the CPU: letterbox, aspect buckets, detection canvases, clips (+ extras).


@pytest.fixture(scope="module")
def sized(tmp_path_factory):
    """48 JPEGs of mixed aspect ratios with width / height attributes (buckets, SHORT_EDGE)."""
    from PIL import Image

    tmp = tmp_path_factory.mktemp("sized")
    rng = np.random.default_rng(1)
    paths, ws, hs = [], [], []
    for i in range(48):
        h, w = (int(v) for v in rng.integers(60, 220, 2))
        y, x = np.mgrid[0:h, 0:w]
        a = np.stack(
            [(x * 255 // w), (y * 255 // h), 128 + 100 * np.sin(x / 6 + y / 9 + i)], -1
        ).astype(np.uint8)
        p = tmp / f"{i:03d}.jpg"
        Image.fromarray(a).save(p, quality=92)
        paths.append(str(p))
        ws.append(w)
        hs.append(h)
    out = str(tmp / "ds")
    fb.index.table(
        out,
        {"image": paths, "label": [i % 3 for i in range(48)], "width": ws, "height": hs},
        file_columns={"image": fb.index.File()},
    )
    return out


@pytest.fixture(scope="module")
def clipds(tmp_path_factory):
    """3 episodes of 20 JPEG frames in order, a float32 [2, 4, 4] flow per frame (raw and FBZC
    columns), each row naming its episode (`track`) and the episode's crop box (`box_x0` ..
    `box_y1`; the 2nd and 3rd past the frame)."""
    from PIL import Image

    tmp = tmp_path_factory.mktemp("clips")
    frames, raw, fbzc = [], [], []
    for e in range(3):
        for t in range(20):
            y, x = np.mgrid[0:96, 0:128]
            a = np.stack(
                [x * 2 + t * 5, y * 2 + e * 60, 128 + 100 * np.sin((x + y) / 5 + t)], -1
            ).astype(np.uint8)
            p = tmp / f"{e}_{t:02d}.jpg"
            Image.fromarray(a).save(p, quality=92)
            frames.append(str(p))
            flow = np.full((2, 4, 4), e * 100 + t, np.float32) + np.arange(
                16, dtype=np.float32
            ).reshape(4, 4)
            q = tmp / f"{e}_{t:02d}.bin"
            q.write_bytes(flow.tobytes())
            raw.append(str(q))
            z = tmp / f"{e}_{t:02d}.fbzc"
            z.write_bytes(fb.writer.encode_blob(flow))
            fbzc.append(str(z))
    out = str(tmp / "ds")
    flow = fb.kinds.Kind(fb.Codec.RAW, dtype=fb.DType.FLOAT32, shape=(2, 4, 4))
    flowz = fb.kinds.Kind(fb.Codec.FBZC, dtype=fb.DType.FLOAT32, shape=(2, 4, 4))
    boxes = [(10, 8, 90, 72), (-20, -10, 100, 80), (60, 40, 150, 110)]
    track = [e for e in range(3) for _ in range(20)]
    box = {
        c: [float(boxes[e][i]) for e in track] for i, c in enumerate(fb.units.box_columns("box"))
    }
    fb.index.table(
        out,
        {"image": frames, "flow": raw, "flowz": fbzc, "track": track, **box},
        file_columns={
            "image": fb.index.File(),
            "flow": fb.index.File(kind=flow),
            "flowz": fb.index.File(kind=flowz),
        },
    )
    return out


def _sized(sized, mode, batch=8, **kw):
    plan_kw, ops = _MODES[mode]
    window = fb.StorageWindow(reuse=2, block_mb=1) if plan_kw.get("window") else None
    batching = fb.Buckets(sizes=plan_kw["buckets"]) if "buckets" in plan_kw else None
    plan = fb.Plan(
        fb.Dataset(sized), global_batch_size=batch, seed=4, window=window, batching=batching
    )
    return fb.Pipeline(plan, fb.Image(**kw), fb.Fields("label")).transform(*ops)


_BUCKETS = [(32, 64), (48, 48), (64, 32)]
#: name -> plan options + .transform() ops of the image-lane modes that pad or vary per batch.
_MODES = {
    "letterbox": ({}, (fb.Resize((48, 48), fit=fb.Fit.CONTAIN),)),
    "center_letterbox": ({}, (fb.Resize((56, 56), fit=fb.Fit.CONTAIN), fb.CenterCrop(48))),
    "cover_buckets": ({"buckets": _BUCKETS}, (fb.Resize(None, fit=fb.Fit.COVER), fb.HFlip())),
    "short_edge": ({}, (fb.ResizeShortestEdge((48, 64), max_size=96, divisibility=16), fb.HFlip())),
    # (window plans: each batch's canvas is its largest image, rounded up)
    "short_edge_window": (
        {"window": True},
        (fb.ResizeShortestEdge((32, 48), max_size=96, divisibility=16), fb.HFlip()),
    ),
}


def _clips(clipds, extra=None, **kw):
    """Clips of 4 frames of each episode, cropped to its box; `extra` names a flow column read
    beside them."""
    plan = fb.Plan(
        fb.Dataset(clipds),
        global_batch_size=3,
        seed=2,
        units=fb.Clips(frames=4, group="track", crop="box", jitter=(0.1, 0.05)),
    )
    more = () if extra is None else (fb.Tensor(extra),)
    return fb.Pipeline(plan, fb.Image(**kw), *more).transform(fb.Resize((32, 40)))


@pytest.mark.parametrize("mode", list(_MODES))
def test_image_modes_on_cpu(sized, mode):
    bs = _take(_sized(sized, mode), 6)
    for b in bs:
        x = b["image"]
        assert (
            isinstance(x, np.ndarray)
            and x.dtype == np.uint8
            and x.ndim == 4
            and x.shape[:2] == (8, 3)
        )
        assert b["failures"] == 0 and x.std() > 0
    again = _take(
        _sized(sized, mode).to_numpy(None, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2))), 6
    )
    for a, c in zip(bs, again):
        # Deterministic whatever the threads.
        assert np.array_equal(a["image"], c["image"])
    if mode in ("letterbox", "center_letterbox"):
        x = np.concatenate([b["image"] for b in bs])
        # Non-square images get black bars: whole black rows or columns at the edges.
        bars = (x.max(axis=(1, 3))[:, 0] == 0) | (x.max(axis=(1, 2))[:, 0] == 0)
        assert bars.any()
    if mode == "cover_buckets":
        shapes = {b["image"].shape[2:] for b in bs}
        assert shapes <= set(_BUCKETS) and len(shapes) >= 2
        for b in bs:
            assert b["image"].shape[2:] == _BUCKETS[b["bucket"]]
    if mode.startswith("short_edge"):
        if mode == "short_edge_window":
            # Per-batch canvases.
            assert len({b["image"].shape for b in bs}) >= 2
        for b in bs:
            h, w = b["image"].shape[2:]
            assert h % 16 == 0 and w % 16 == 0 and h <= 96 and w <= 96
            sz = b["image_size"]
            assert sz.shape == (8, 2) and (sz[:, 0] <= h).all() and (sz[:, 1] <= w).all()
            for img, (ih, iw) in zip(b["image"], sz):
                # Zeros past it (the edge row / column may be partly covered: DCT scales round up).
                assert (
                    img[:, ih + 1 :, :].max(initial=0) == 0
                    and img[:, :, iw + 1 :].max(initial=0) == 0
                )
                assert img[:, :ih, :iw].std() > 0


@pytest.mark.parametrize(
    "resize,crop",
    [(48, (48, 96)), (48, (96, 48)), (48, (80, 80)), ((48, 64), (80, 80)), (64, (64, 64))],
)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=gpu)])
def test_center_crop_past_the_image_is_black(sized, resize, crop, device):
    """As torchvision's: the image is not stretched to the crop."""
    torch = pytest.importorskip("torch")
    TF = pytest.importorskip("torchvision.transforms.functional")
    from PIL import Image

    plan = fb.Plan(fb.Dataset(sized), global_batch_size=48, seed=4)
    image = fb.Image(dct_scaling=False)
    pipe = fb.Pipeline(plan, image).transform(fb.Resize(resize), fb.CenterCrop(crop))
    b = next(iter(pipe.to_torch(device).steps()))[1]
    files = Path(sized).parent
    for got, row in zip(b["image"].cpu().numpy().astype(int), b["row"]):
        im = Image.open(files / f"{int(row):03d}.jpg").convert("RGB")
        im = TF.resize(im, resize if isinstance(resize, int) else list(resize))
        w, h = im.size
        want = np.asarray(TF.center_crop(im, list(crop))).transpose(2, 0, 1).astype(int)
        # The image's area of the output, and the border around it (not the pixels between the
        # two: torchvision rounds the resized size and the offset).
        y = np.abs(np.arange(crop[0]) + 0.5 - crop[0] / 2)[:, None]
        x = np.abs(np.arange(crop[1]) + 0.5 - crop[1] / 2)[None]
        image, border = (y < h / 2 - 2) & (x < w / 2 - 2), (y > h / 2 + 2) | (x > w / 2 + 2)
        assert not got[:, border].any() and not want[:, border].any()
        assert np.abs(got - want)[:, image].mean() < 8


@pytest.mark.parametrize("extra", [None, "flow", "flowz"])
def test_clips_on_cpu(clipds, extra):
    bs = _take(_clips(clipds, extra), 4)
    for b in bs:
        x = b["image"]
        assert isinstance(x, np.ndarray) and x.shape == (3, 4, 3, 32, 40) and x.dtype == np.uint8
        assert b["row"].shape == (3, 4) and b["crop"].shape == (3, 4, 4) and b["unit"].shape == (3,)
        assert b["failures"] == 0 and x.std() > 0
        rows = np.asarray(b["row"])
        # Consecutive frames.
        assert (np.diff(rows, axis=1) <= 1).all()
        if extra is not None:
            f = b[extra]
            assert isinstance(f, np.ndarray) and f.dtype == np.float32 and f.shape == (3, 2, 4, 4)
            first = rows[:, 0]
            want = (
                np.full((3, 2, 4, 4), 0, np.float32)
                + ((first // 20) * 100 + first % 20)[:, None, None, None]
            )
            assert np.array_equal(f, want + np.arange(16, dtype=np.float32).reshape(4, 4))
    # A box past the frame repeats the frame's edge (no black).
    u1 = [b["image"][i] for b in bs for i in range(3) if int(b["unit"][i]) == 1]
    assert u1 and min(int(c.max(axis=(0, 2, 3)).min()) for c in u1) > 0


@gpu
@pytest.mark.parametrize("mode", list(_MODES))
def test_image_modes_cpu_equals_gpu_cpu_resize_and_close_to_gpu(sized, mode):
    # Bit-identical to the GPU lane with resize=CPU; within the GPU kernel's resampling tolerance
    # (same crops / canvases / draws; bars and padding agree).
    cpu = _take(_sized(sized, mode), 6)
    dev_cpu = _take(_sized(sized, mode, resize_on=fb.ResizeOn.CPU).to_numpy(0), 6)
    dev = _take(_sized(sized, mode).to_numpy(0), 6)
    d = []
    for a, b, c in zip(cpu, dev_cpu, dev):
        assert np.array_equal(a["image"], b["image"])
        assert a["image"].shape == c["image"].shape and list(a["row"]) == list(c["row"])
        if mode.startswith("short_edge"):
            assert np.array_equal(a["image_size"], c["image_size"])
        d.append(np.abs(a["image"].astype(np.int16) - c["image"].astype(np.int16)).ravel())
    d = np.concatenate(d)
    print(
        f"{mode}: cpu vs gpu resize: mean {d.mean():.3f} "
        f"p99 {np.percentile(d, 99):.1f} max {d.max()}"
    )
    assert d.mean() < 2.0 and np.percentile(d, 99) <= 12
    # The padding (letterbox bars, the canvas past each image) is the same pixels on both.
    for a, c in zip(cpu, dev):
        za, zc = a["image"].max(1) == 0, c["image"].max(1) == 0
        assert (za == zc).mean() > 0.98


@gpu
@pytest.mark.parametrize("fmt", ["raw", "fbzc"])
def test_clips_cpu_equals_gpu_cpu_resize_and_close_to_gpu(clipds, fmt):
    x = "flow" if fmt == "raw" else "flowz"
    cpu = _take(_clips(clipds, x), 4)
    dev_cpu = _take(_clips(clipds, x, resize_on=fb.ResizeOn.CPU).to_numpy(0), 4)
    dev = _take(_clips(clipds, x).to_numpy(0), 4)
    d = []
    for a, b, c in zip(cpu, dev_cpu, dev):
        assert np.array_equal(a["image"], b["image"]) and np.array_equal(a[x], b[x])
        assert np.array_equal(a[x], c[x]) and np.array_equal(a["crop"], c["crop"])
        d.append(np.abs(a["image"].astype(np.int16) - c["image"].astype(np.int16)).ravel())
    d = np.concatenate(d)
    print(
        f"clips: cpu vs gpu resize: mean {d.mean():.3f} "
        f"p99 {np.percentile(d, 99):.1f} max {d.max()}"
    )
    assert d.mean() < 2.0 and np.percentile(d, 99) <= 12


def test_explain_reports_the_cpu_path(root):
    p = _pipe(root, batch=4)
    it = p.steps()
    for _ in range(8):
        next(it)
    r = p.explain()
    it.close()
    f = [x for x in r.findings if x.title == "This pipeline runs on the CPU"]
    assert (
        len(f) == 1
        and "resize_on=forebay.ResizeOn.GPU" in f[0].why
        and any(s.startswith("device: the CPU") for s in r.summary)
    )


def test_explain_after_an_epoch_loop(root):
    """`for step, batch in pipe.epoch(e)` iterates a copy; stats() and explain() report that
    epoch."""
    p = _pipe(root, batch=4)
    n = sum(1 for _ in p.epoch(0))
    assert p.stats()["steps"] == n
    assert any(s.startswith("delivered:") for s in p.explain().summary)


def test_stage_threads_size_the_pipelines_own_pool(root):
    """Tuning(stage_threads=) sizes the CPU stages' pool, one per pipeline; batches do not depend on
    it."""
    from forebay.host import stage_pool

    seen = []

    def probe(b):
        seen.append(stage_pool().threads)
        return b

    def pipe(t):
        return (
            _pipe(root, batch=4)
            .transform(fb.HFlip(0.5), fb.ColorJitter(0.4, 0.4, 0.4), fb.Normalize())
            .map(probe)
            .to_numpy(tuning=t)
        )

    a = _take(pipe(fb.Tuning(stages=fb.tuning.Stages(threads=3))), 2)
    assert seen == [3, 3]
    b = _take(pipe(fb.Tuning(stages=fb.tuning.Stages(threads=1))), 2)
    assert seen[2:] == [1, 1]
    assert all(np.array_equal(x["image"], y["image"]) for x, y in zip(a, b))
    # (the lanes' threads set too: their default is this machine's share of the cores)
    p = pipe(fb.Tuning(stages=fb.tuning.Stages(threads=3), loader=fb.tuning.Loader(threads=2)))
    it = p.steps()
    for _ in range(4):
        next(it)
    r = p.explain()
    it.close()
    s = next(x for x in r.summary if x.startswith("device: the CPU"))
    assert "2 per engine" in s and "3 stage threads" in s
