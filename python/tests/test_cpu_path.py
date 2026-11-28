"""The CPU path: the image lane producing batches with no GPU (to_numpy(), to_torch("cpu"), to_dlpack(None), or no
to_*() call). These tests need no GPU and pass with CUDA_VISIBLE_DEVICES=""; the comparisons against the GPU lane
need FOREBAY_GPU_TESTS=1."""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import forebay as fb
from forebay import _forebay

pytestmark = pytest.mark.skipif(not hasattr(_forebay, "ImageLane"), reason="needs forebay's engine (cuda build)")
gpu = pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1",
                         reason="needs FOREBAY_GPU_TESTS=1 (compares with the GPU lane)")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    from PIL import Image

    from forebay.tools.index_files import index_files

    tmp = tmp_path_factory.mktemp("cpu")
    rng = np.random.default_rng(0)
    for c in ("a", "b"):
        d = tmp / "img" / c
        d.mkdir(parents=True)
        for i in range(24):
            h, w = (int(v) for v in rng.integers(80, 200, 2))
            y, x = np.mgrid[0:h, 0:w]
            a = np.stack([(x * 255 // w), (y * 255 // h), ((x * y + 37 * i) % 256)], -1).astype(np.uint8)
            Image.fromarray(a).save(d / f"{i:03d}.jpg", quality=90)
    out = str(tmp / "ds")
    os.makedirs(out)
    index_files(out, str(tmp / "img" / "**" / "*.jpg"), label="parent")
    return out


def _pipe(root, batch=8, **kw):
    return fb.Pipeline(fb.Plan(fb.Dataset(root), batch=batch, seed=3)).image(size=48, **kw)


def _take(p, n=3):
    out = []
    it = iter(p)
    for _, b in it:
        out.append(b)
        if len(out) == n:
            break
    it.close()
    return out


def _run(code, **env):
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=300,
                       env={**os.environ, **env})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return r.stdout


def test_default_is_host_numpy_without_cuda_or_torch(root):
    # No to_*() call: host NumPy batches; neither torch nor libcuda is loaded (also with no visible GPU).
    out = _run(f"""
        import sys
        import numpy as np
        import forebay as fb
        p = fb.Pipeline(fb.Plan(fb.Dataset({root!r}), batch=8, seed=3)).image(size=48)
        it = iter(p)
        _, b = next(it)
        x = b["image"]
        assert isinstance(x, np.ndarray) and x.dtype == np.uint8 and x.shape == (8, 3, 48, 48), (type(x), x.shape)
        assert isinstance(b["label"], np.ndarray) and b["label"].dtype == np.int64
        assert x.std() > 0
        it.close()
        assert "torch" not in sys.modules
        assert "libcuda" not in open("/proc/self/maps").read()
        print("ok")
    """, CUDA_VISIBLE_DEVICES="")
    assert out.strip().endswith("ok")


def test_to_numpy_none_matches_default_and_is_deterministic(root):
    a = _take(_pipe(root))
    b = _take(_pipe(root).to_numpy())
    c = _take(_pipe(root).to_numpy(None, threads=2))
    for x, y, z in zip(a, b, c):
        assert np.array_equal(x["image"], y["image"]) and np.array_equal(x["image"], z["image"])
        assert np.array_equal(x["label"], y["label"]) and list(x["row"]) == list(z["row"])
        assert x["image"].flags.writeable and x["image"].flags.c_contiguous


def test_many_batches_recycle_memory(root):
    # More batches than the lane has staging regions: each comes back once its arrays are gone; a batch
    # still viewed is never overwritten.
    it = iter(_pipe(root, batch=4).to_numpy())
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
    got = _take(_pipe(root).to_torch("cpu", threads=2))
    for r, g in zip(ref, got):
        x = g["image"]
        assert isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype == torch.uint8
        assert np.array_equal(x.numpy(), r["image"])
        assert g["label"].device.type == "cpu" and np.array_equal(g["label"].numpy(), r["label"])
    got = _take(_pipe(root).to_torch(torch.device("cpu")), 1)
    assert got[0]["image"].device.type == "cpu"
    # .map stages run inline on the CPU tensors.
    m = _take(_pipe(root).map(lambda b: {**b, "image": b["image"].float() / 255}).to_torch("cpu"), 1)
    assert m[0]["image"].dtype == torch.float32 and float(m[0]["image"].max()) <= 1.0


def test_host_tensor_dlpack_and_buffer(root):
    torch = pytest.importorskip("torch")
    ref = _take(_pipe(root), 3)
    it = iter(_pipe(root).to_dlpack(None))
    bs = [next(it)[1] for _ in range(3)]
    t = bs[0]["image"]
    assert isinstance(t, _forebay.HostTensor)
    assert t.shape == [8, 3, 48, 48] and t.dtype == "uint8" and t.strides is None and t.device == -1
    assert t.ndim == 4 and t.nbytes == 8 * 3 * 48 * 48 and t.__dlpack_device__() == (1, 0)
    assert "HostTensor(uint8 [8, 3, 48, 48] on cpu)" == repr(t)
    # Buffer protocol: zero-copy, writable, every view shares the memory.
    v1, v2 = np.asarray(t), np.asarray(t)
    assert v1.shape == (8, 3, 48, 48) and np.shares_memory(v1, v2) and np.array_equal(v1, ref[0]["image"])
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
        np.asarray(t)  # (not a silent 0-d object array)
    # np.from_dlpack, reinterpret and copy_to_host.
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
        (dict(resize=fb.Resize.GPU), "resize=fb.Resize.GPU"),
        (dict(jpeg=fb.Jpeg.GPU), "jpeg="),
        (dict(jpeg=fb.Jpeg.HARDWARE), "jpeg="),
        (dict(format=fb.ImageFormat.FBZC, decompress=fb.Decompress.GPU), "decompress=fb.Decompress.GPU"),
        (dict(crop=fb.Crop.CENTER, letterbox=True), "letterbox"),
        (dict(crop=fb.Crop.SHORT_EDGE, short_edge=48), "SHORT_EDGE"),
    ]
    for kw, msg in cases:
        with pytest.raises(RuntimeError, match=msg):
            _take(_pipe(root, **kw), 1)
    plan = fb.Plan(fb.Dataset(root), batch=8, seed=3, window=fb.Window(gpu_pool_mb=4096))
    with pytest.raises(RuntimeError, match="gpu_pool_mb"):
        _take(fb.Pipeline(plan).image(size=48), 1)
    # The engine rejects them too (named), never falls back.
    with pytest.raises(RuntimeError, match="resize=\"gpu\""):
        _forebay.ImageLane(root, 8, (48, 48), device=None, resize="gpu")


def test_gpu_stages_and_other_lanes_raise_on_cpu(root):
    p = _pipe(root)
    stages = [(p.augment(fb.HFlip(0.5)), "Augment"),
              (p.mixup(fb.Mixup(num_classes=2)), "MixupStage"),
              (p.geometric(fb.RandomAffine(degrees=10)), "Geometric")]
    for q, name in stages:
        with pytest.raises(RuntimeError, match=f"{name} stage runs on a CUDA device only"):
            _take(q, 1)
        with pytest.raises(RuntimeError, match=f"{name} stage"):
            _take(q.to_torch("cpu"), 1)
    with pytest.raises(RuntimeError, match="video lane"):
        _take(fb.Pipeline(fb.Plan(fb.Dataset(root), batch=8)).video(), 1)
    with pytest.raises(RuntimeError, match="tensor lane"):
        _take(fb.Pipeline(fb.Plan(fb.Dataset(root), batch=8)).tensor("label", fb.DType.INT64), 1)
    with pytest.raises(RuntimeError, match="to_jax delivers to a CUDA device"):
        fb.arrays.adapter("jax", None)
    with pytest.raises(ValueError, match="list of CUDA devices"):
        p.to_torch(["cuda:0", "cpu"])


def test_cuda_device_without_gpu_raises(root):
    # Asking for a GPU where none is visible is an error, not a silent CPU fallback (and not a panic).
    out = _run(f"""
        import forebay as fb
        p = fb.Pipeline(fb.Plan(fb.Dataset({root!r}), batch=8, seed=3)).image(size=48).to_dlpack(0)
        try:
            next(iter(p))
        except RuntimeError as e:
            print("RuntimeError", e)
    """, CUDA_VISIBLE_DEVICES="")
    assert "RuntimeError" in out


def test_first_pipeline_flow_on_cpu(tmp_path):
    # docs/getting-started/first-pipeline.md without a GPU: index, plan, decode + crop, a NumPy normalise map.
    snip = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "snippets", "make_toy_images.py")
    subprocess.run([sys.executable, os.path.abspath(snip)], cwd=tmp_path, check=True, timeout=300)
    out = _run(f"""
        import os
        import numpy as np
        import forebay as fb
        from forebay.tools.index_files import index_files
        os.chdir({str(tmp_path)!r})
        index_files("data/ds", "data/images/**/*.jpg", label="parent")
        plan = fb.Plan(fb.Dataset("data/ds"), batch=64, seed=0)
        mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None] * 255
        std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None] * 255
        pipe = (fb.Pipeline(plan)
                .image(size=224)
                .map(lambda b: {{**b, "image": (b["image"] - mean) / std}})
                .to_numpy())
        for step, batch in pipe:
            x, y = batch["image"], batch["label"]
            print(step, x.shape, x.dtype, y.shape, y.dtype)
            assert x.shape == (64, 3, 224, 224) and x.dtype == np.float32 and y.shape == (64,)
            if step == 2:
                break
        print("ok")
    """, CUDA_VISIBLE_DEVICES="")
    assert out.strip().endswith("ok")


@gpu
@pytest.mark.parametrize("kw", [dict(), dict(crop=fb.Crop.CENTER, crop_resize=56),
                                dict(interpolation=fb.Interpolation.BICUBIC, flip=True)])
def test_cpu_lane_equals_gpu_lane_cpu_resize(root, kw):
    # Same CPU decode + resize code on both lanes: bit-identical batches (the GPU lane only uploads them).
    cpu = _take(_pipe(root, **kw), 4)
    dev = _take(_pipe(root, resize=fb.Resize.CPU, **kw).to_numpy(0), 4)
    for a, b in zip(cpu, dev):
        assert np.array_equal(a["image"], b["image"])
        assert np.array_equal(a["label"], b["label"]) and list(a["row"]) == list(b["row"])
        assert np.array_equal(a["crop"], b["crop"], equal_nan=True)


@gpu
def test_cpu_lane_close_to_gpu_resize(root):
    # The default GPU lane resizes with the crop_resize kernel (footprint-averaged bilinear) instead of the CPU's
    # antialiased convolution (fast_image_resize): same crops (the same seeded draws), pixels within a few levels.
    # Measured on this data (48 px from 80-200 px JPEGs, 4 batches of 8, RTX 2060 SUPER): mean |diff| 0.81 levels,
    # 99th percentile 6, max 30 (sharp edges of the synthetic pattern).
    cpu = np.concatenate([b["image"] for b in _take(_pipe(root), 4)]).astype(np.int16)
    dev = np.concatenate([b["image"] for b in _take(_pipe(root).to_numpy(0), 4)]).astype(np.int16)
    d = np.abs(cpu - dev)
    print(f"cpu vs gpu resize: mean {d.mean():.3f} p99 {np.percentile(d, 99):.1f} max {d.max()}")
    assert d.mean() < 2.0 and np.percentile(d, 99) <= 12
