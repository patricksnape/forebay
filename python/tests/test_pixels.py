"""forebay.Pixels: images at their stored depth and channels through the image lane (CPU and
GPU)."""

import os
import struct

import numpy as np
import pytest

import forebay

PIL = pytest.importorskip("PIL.Image")
GPU = bool(os.environ.get("FOREBAY_GPU_TESTS"))
DEVICES = ["cpu"] + (["cuda:0"] if GPU else [])


def _tiff(path, a):
    """An uncompressed TIFF of `a` ([H, W] or [H, W, C]; uint8 / uint16 / float32), every band a
    sample."""
    a = a if a.ndim == 3 else a[..., None]
    h, w, c = a.shape
    data = np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes()
    bits, fmt = a.dtype.itemsize * 8, 3 if a.dtype.kind == "f" else 1
    # Tag, type, count, value or bytes.
    tags = []
    extra = b""
    # 8 header bytes, then the IFD, the out-of-line values and the strip.
    after = 8

    def short_array(v):
        return struct.pack(f"<{len(v)}H", *v)

    entries = [
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, c, [bits] * c),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, None),
        (277, 3, 1, c),
        (278, 4, 1, h),
        (279, 4, 1, len(data)),
        (284, 3, 1, 1),
    ]
    if c > 1:
        entries.append((338, 3, c - 1, [0] * (c - 1)))
    entries.append((339, 3, c, [fmt] * c))
    ifd_size = 2 + 12 * len(entries) + 4
    out_of_line = after + ifd_size
    for tag, typ, count, v in entries:
        if isinstance(v, list) and len(v) > 2:
            tags.append((tag, typ, count, struct.pack("<I", out_of_line + len(extra))))
            extra += short_array(v)
        elif isinstance(v, list):
            tags.append((tag, typ, count, short_array(v).ljust(4, b"\0")))
        else:
            tags.append((tag, typ, count, v))
    strip = out_of_line + len(extra)
    ifd = struct.pack("<H", len(tags))
    for tag, typ, count, v in tags:
        if v is None:
            v = strip
        val = (
            v
            if isinstance(v, bytes)
            else (struct.pack("<HH", v, 0) if typ == 3 else struct.pack("<I", v))
        )
        ifd += struct.pack("<HHI", tag, typ, count) + val
    ifd += struct.pack("<I", 0)
    with open(path, "wb") as f:
        f.write(b"II*\0" + struct.pack("<I", 8) + ifd + extra + data)


def _planar_tiff(path, a):
    """An uncompressed RGB TIFF of `a` [H, W, 3] with its channels in three planes, one after
    another."""
    h, w, _ = a.shape
    size = h * w * a.dtype.itemsize
    data = np.ascontiguousarray(a.transpose(2, 0, 1)).tobytes()
    at = 8 + len(data)
    entries = [
        (256, [w]),
        (257, [h]),
        (258, [a.dtype.itemsize * 8] * 3),
        (259, [1]),
        (262, [2]),
        (273, [8 + k * size for k in range(3)]),
        (277, [3]),
        (278, [h]),
        (279, [size] * 3),
        (284, [2]),
    ]
    more = at + 2 + 12 * len(entries) + 4
    ifd, extra = struct.pack("<H", len(entries)), b""
    for tag, v in entries:
        packed = struct.pack(f"<{len(v)}H", *v)
        if len(v) > 2:
            extra, packed = extra + packed, struct.pack("<I", more + len(extra))
        ifd += struct.pack("<HHI", tag, 3, len(v)) + packed.ljust(4, b"\0")
    path.write_bytes(b"II*\0" + struct.pack("<I", at) + data + ifd + struct.pack("<I", 0) + extra)


def _dataset(tmp_path, images, ext, write):
    d = tmp_path / "img" / "a"
    d.mkdir(parents=True)
    for i, a in enumerate(images):
        write(d / f"{i:02d}.{ext}", a)
    root = str(tmp_path / "ds")
    forebay.index.files(
        root, str(tmp_path / "img" / "**" / f"*.{ext}"), fields_from_path=forebay.index.IMAGE_FOLDER
    )
    return root


def _batch(root, device, pixels, *ops, n=4):
    plan = forebay.Plan(
        forebay.Dataset(root), global_batch_size=n, shuffle=forebay.Shuffle.NONE, seed=3
    )
    pipe = forebay.Pipeline(plan, forebay.Image(pixels=pixels)).transform(*ops)
    out = pipe.to_torch(device) if device != "cpu" else pipe.to_numpy()
    _, b = next(out.steps())
    x = b["image"]
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def _png(path, a):
    PIL.fromarray(a).save(path)


RNG = np.random.default_rng(0)


@pytest.mark.parametrize("device", DEVICES)
def test_sixteen_bit_grey_png_keeps_its_samples(tmp_path, device):
    images = [RNG.integers(0, 65536, (24, 32), dtype=np.uint16) for _ in range(4)]
    root = _dataset(tmp_path, images, "png", _png)
    px = forebay.Pixels(channels=None, dtype=forebay.DType.UINT16)
    x = _batch(root, device, px, forebay.Resize((24, 32)))
    assert x.shape == (4, 1, 24, 32) and x.dtype == np.uint16
    assert np.array_equal(x[:, 0], np.stack(images))


@pytest.mark.parametrize("device", DEVICES)
def test_multiband_and_float_tiffs_keep_every_band(tmp_path, device):
    bands = [RNG.integers(0, 65536, (20, 28, 5), dtype=np.uint16) for _ in range(4)]
    root = _dataset(tmp_path / "u16", bands, "tif", _tiff)
    x = _batch(
        root,
        device,
        forebay.Pixels(channels=None, dtype=forebay.DType.UINT16),
        forebay.Resize((20, 28)),
    )
    assert x.shape == (4, 5, 20, 28)
    assert np.array_equal(x.transpose(0, 2, 3, 1), np.stack(bands))
    floats = [RNG.normal(size=(20, 28)).astype(np.float32) for _ in range(4)]
    root = _dataset(tmp_path / "f32", floats, "tif", _tiff)
    x = _batch(
        root,
        device,
        forebay.Pixels(channels=1, dtype=forebay.DType.FLOAT32),
        forebay.Resize((20, 28)),
    )
    assert x.dtype == np.float32 and np.array_equal(x[:, 0], np.stack(floats))


@pytest.mark.parametrize("device", DEVICES)
def test_alpha_is_kept_or_dropped_and_grey_repeats(tmp_path, device):
    rgba = [RNG.integers(0, 256, (16, 16, 4), dtype=np.uint8) for _ in range(4)]
    root = _dataset(tmp_path, rgba, "png", _png)
    four = _batch(root, device, forebay.Pixels(channels=4), forebay.Resize((16, 16)))
    assert np.array_equal(four.transpose(0, 2, 3, 1), np.stack(rgba))
    wide = _batch(
        root,
        device,
        forebay.Pixels(channels=3, dtype=forebay.DType.UINT16),
        forebay.Resize((16, 16)),
    )
    assert np.array_equal(
        wide.transpose(0, 2, 3, 1), np.stack(rgba)[..., :3].astype(np.uint16) * 257
    )


@pytest.mark.skipif(not GPU, reason="GPU test")
@pytest.mark.parametrize(
    "interp",
    list(forebay.Interpolation),
)
def test_cpu_and_gpu_crops_agree(tmp_path, interp):
    images = [RNG.integers(0, 65536, (40, 50, 2), dtype=np.uint16) for _ in range(4)]
    root = _dataset(tmp_path, images, "tif", _tiff)
    px = forebay.Pixels(channels=2, dtype=forebay.DType.UINT16)
    ops = (forebay.RandomResizedCrop(24, interpolation=interp), forebay.HFlip())
    a = _batch(root, "cpu", px, *ops).astype(np.int64)
    b = _batch(root, "cuda:0", px, *ops).astype(np.int64)
    assert np.abs(a - b).max() <= 1


@pytest.mark.skipif(not GPU, reason="GPU test")
def test_eight_bit_layouts_match_the_rgb_lane(tmp_path):
    images = [RNG.integers(0, 256, (30, 40, 3), dtype=np.uint8) for _ in range(4)]
    root = _dataset(tmp_path, images, "png", _png)
    ops = (
        forebay.RandomResizedCrop(20, interpolation=forebay.Interpolation.BICUBIC),
        forebay.HFlip(),
    )
    rgb = _batch(root, "cuda:0", None, *ops)
    four = _batch(root, "cuda:0", forebay.Pixels(channels=4), *ops)
    assert np.array_equal(four[:, :3], rgb) and (four[:, 3] == 255).all()


@pytest.mark.parametrize("device", DEVICES)
def test_normalize_scales_by_the_dtype_and_normalises_each_channel(tmp_path, device):
    bands = [RNG.integers(0, 65536, (12, 12, 2), dtype=np.uint16) for _ in range(4)]
    root = _dataset(tmp_path, bands, "tif", _tiff)
    px = forebay.Pixels(channels=2, dtype=forebay.DType.UINT16)
    x = _batch(
        root, device, px, forebay.Resize((12, 12)), forebay.Normalize((0.5, 0.25), (0.2, 0.1))
    )
    want = (
        np.stack(bands).transpose(0, 3, 1, 2) / 65535.0 - np.array([0.5, 0.25])[:, None, None]
    ) / np.array([0.2, 0.1])[:, None, None]
    assert x.dtype == np.float32 and np.allclose(x, want, atol=1e-5)


def test_other_transforms_and_decoders_are_refused(tmp_path):
    root = _dataset(tmp_path, [RNG.integers(0, 256, (8, 8), dtype=np.uint8)], "png", _png)
    plan = forebay.Plan(forebay.Dataset(root), global_batch_size=1)
    px = forebay.Pixels(channels=1)
    with pytest.raises(ValueError, match="ColorJitter"):
        forebay.Pipeline(plan, forebay.Image(pixels=px)).transform(
            forebay.Resize((8, 8)), forebay.ColorJitter(0.2)
        )
    with pytest.raises(ValueError, match="1 means"):
        forebay.Pipeline(plan, forebay.Image(pixels=px)).transform(
            forebay.Resize((8, 8)), forebay.Normalize()
        )
    with pytest.raises(ValueError, match="8-bit RGB only"):
        forebay.Pipeline(plan, forebay.Image(pixels=px, jpeg=forebay.On.GPU))
    with pytest.raises(ValueError, match="UINT8, UINT16 or FLOAT32"):
        forebay.Pixels(dtype=forebay.DType.INT32)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bands", [3, 4])
def test_colour_becomes_grey_as_pillow_converts_it(tmp_path, device, bands):
    images = [RNG.integers(0, 256, (16, 16, bands), dtype=np.uint8) for _ in range(4)]
    root = _dataset(tmp_path, images, "png", _png)
    x = _batch(root, device, forebay.Pixels(channels=1), forebay.Resize((16, 16)))
    want = np.stack([np.asarray(PIL.fromarray(a[..., :3]).convert("L")) for a in images])
    assert x.dtype == np.uint8 and np.array_equal(x[:, 0], want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["RGB", "L", "CMYK"])
def test_a_jpeg_becomes_grey(tmp_path, device, mode):
    y, x = np.mgrid[:48, :64]
    smooth = np.stack([x * 4, y * 5, (x + y) * 2], -1).astype(np.uint8)

    def write(path, a):
        PIL.fromarray(a).convert(mode).save(path, quality=95)

    root = _dataset(tmp_path, [np.roll(smooth, 8 * i, 1) for i in range(4)], "jpg", write)
    got = _batch(root, device, forebay.Pixels(channels=1), forebay.Resize((48, 64)))
    files = sorted((tmp_path / "img" / "a").iterdir())
    if mode == "CMYK":
        want = np.stack([np.asarray(PIL.open(f).convert("RGB").convert("L")) for f in files])
    else:
        # (the stored brightness, which Pillow's draft mode reads too)
        want = np.stack([_luma(f) for f in files])
    off = np.abs(got[:, 0].astype(int) - want.astype(int)).max()
    assert got.shape == (4, 1, 48, 64) and off <= (2 if mode == "CMYK" else 0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dct", [True, False])
@pytest.mark.parametrize(
    "interp",
    list(forebay.Interpolation),
)
def test_a_grey_jpeg_crops_as_its_rgb_batch(tmp_path, device, dct, interp):
    y, x = np.mgrid[:240, :320]
    images = [(127 + 120 * np.sin(x / (5 + i) + y / 9)).astype(np.uint8) for i in range(8)]

    def write(path, a):
        PIL.fromarray(a).save(path, quality=95)

    root = _dataset(tmp_path, images, "jpg", write)
    plan = forebay.Plan(
        forebay.Dataset(root), global_batch_size=8, shuffle=forebay.Shuffle.NONE, seed=3
    )
    chains = [
        (forebay.RandomResizedCrop(32, interpolation=interp), forebay.HFlip()),
        (forebay.Resize((48, 48), fit=forebay.Fit.CONTAIN, interpolation=interp),),
    ]
    for ops in chains:
        got = []
        for pixels in (forebay.Pixels(channels=1), forebay.Pixels()):
            image = forebay.Image(pixels=pixels, dct_scaling=dct)
            pipe = forebay.Pipeline(plan, image).transform(*ops)
            out = pipe.to_torch(device) if device != "cpu" else pipe.to_numpy()
            batch = next(out.steps())[1]["image"]
            got.append(batch.cpu().numpy() if hasattr(batch, "cpu") else np.asarray(batch))
        one, rgb = got
        off = np.abs(one[:, 0].astype(int) - rgb[:, 1].astype(int))
        # (the CPU places area footprints in float64 for 8-bit RGB, in float32 for one channel)
        rounding = interp is forebay.Interpolation.AREA and device == "cpu"
        assert one.shape[1] == 1 and off.max() <= rounding and (off > 0).mean() < 0.01


def _luma(path):
    im = PIL.open(path)
    im.draft("L", im.size)
    assert im.mode == "L"
    return np.asarray(im)


def test_a_file_of_many_bands_does_not_become_grey(tmp_path):
    root = _dataset(
        tmp_path, [RNG.integers(0, 256, (8, 8, 5), dtype=np.uint8) for _ in range(2)], "tif", _tiff
    )
    plan = forebay.Plan(forebay.Dataset(root), global_batch_size=2)
    pipe = forebay.Pipeline(plan, forebay.Image(pixels=forebay.Pixels(channels=1))).transform(
        forebay.Resize((8, 8))
    )
    # (every image of the step fails, so none can replace them: the step fails)
    with pytest.raises(RuntimeError, match="every sample of step 0 failed"):
        next(pipe.to_numpy().steps())


@pytest.mark.parametrize("device", DEVICES)
def test_grayscale_leaves_one_channel_after_the_colour_transforms(tmp_path, device):
    images = [RNG.integers(0, 256, (24, 32, 3), dtype=np.uint8) for _ in range(4)]
    root = _dataset(tmp_path, images, "png", _png)
    size = forebay.Resize((24, 32))
    x = _batch(root, device, forebay.Pixels(), size, forebay.Grayscale())
    want = np.stack(images) @ np.array([0.2989, 0.587, 0.114])
    assert x.shape == (4, 1, 24, 32) and x.dtype == np.uint8
    assert np.abs(x[:, 0].astype(np.float32) - want).max() <= 1.0
    n = _batch(
        root, device, forebay.Pixels(), size, forebay.Grayscale(), forebay.Normalize((0.5,), (0.2,))
    )
    assert n.dtype == np.float32
    assert np.abs(n[:, 0] - (want / 255 - 0.5) / 0.2).max() < 1e-5
    jittered = _batch(
        root, device, forebay.Pixels(), size, forebay.ColorJitter(0.5, 0.5), forebay.Grayscale()
    )
    assert jittered.shape == x.shape and jittered.dtype == np.uint8
    assert np.abs(jittered.astype(np.float32) - x.astype(np.float32)).max() > 1.0


def test_grayscale_checks_the_settings_given_per_channel(tmp_path):
    from forebay.augment import params

    keys = np.arange(2)
    grey = forebay.Grayscale()
    with pytest.raises(ValueError, match="one mean and one std"):
        params([grey, forebay.Normalize()], keys, 8, 8)
    with pytest.raises(ValueError, match="three means and stds, not 1"):
        params([forebay.Normalize((0.5,), (0.5,))], keys, 8, 8)
    with pytest.raises(ValueError, match="bgr=True"):
        params([grey, forebay.Normalize((0.5,), (0.5,), bgr=True)], keys, 8, 8)
    with pytest.raises(ValueError, match="one number after Grayscale"):
        params([grey, forebay.RandomErasing(value=(0.1, 0.2, 0.3))], keys, 8, 8)
    with pytest.raises(ValueError, match="in that order"):
        params([grey, forebay.ColorJitter(0.2)], keys, 8, 8)
    root = _dataset(tmp_path, [RNG.integers(0, 256, (8, 8), dtype=np.uint8)], "png", _png)
    plan = forebay.Plan(forebay.Dataset(root), global_batch_size=1)
    image = forebay.Image(pixels=forebay.Pixels(channels=1))
    with pytest.raises(ValueError, match="read the images without pixels="):
        forebay.Pipeline(plan, image).transform(forebay.Resize((8, 8)), forebay.ColorJitter(0.2))


def _jp2(path, a):
    PIL.fromarray(a).save(path, irreversible=False)


@pytest.mark.skipif(not GPU, reason="GPU test")
@pytest.mark.parametrize("kind", ["rgb", "grey16"])
def test_gpu_jpeg2000_matches_the_cpu_decoder(tmp_path, kind):
    pytest.importorskip("nvidia.nvjpeg2k")
    pytest.importorskip("torch")
    if kind == "rgb":
        images, px = [RNG.integers(0, 256, (60, 80, 3), dtype=np.uint8) for _ in range(6)], None
    else:
        images = [RNG.integers(0, 65536, (60, 80), dtype=np.uint16) for _ in range(6)]
        px = forebay.Pixels(channels=None, dtype=forebay.DType.UINT16)
    root = _dataset(tmp_path, images, "jp2", _jp2)

    def run(j2k, *ops):
        plan = forebay.Plan(
            forebay.Dataset(root), global_batch_size=6, shuffle=forebay.Shuffle.NONE, seed=3
        )
        pipe = (
            forebay.Pipeline(plan, forebay.Image(pixels=px, jpeg2000=j2k))
            .transform(*ops)
            .to_torch("cuda:0")
        )
        it = pipe.steps()
        _, b = next(it)
        gpu = sum(lane.counters().get("gpu_jpeg", 0) for lane in pipe._state["stats"]["lanes"])
        return b["image"].cpu().numpy().astype(np.int64), gpu

    whole = (forebay.Resize((60, 80)),)
    a, _ = run(forebay.On.CPU, *whole)
    b, gpu = run(forebay.On.GPU, *whole)
    assert gpu >= 6 and np.array_equal(a, b)
    crops = (forebay.RandomResizedCrop(32), forebay.HFlip())
    a, _ = run(forebay.On.CPU, *crops)
    b, _ = run(forebay.On.GPU, *crops)
    assert np.abs(a - b).max() <= 1


@pytest.mark.skipif(not GPU, reason="GPU test")
def test_gpu_jpeg2000_gives_every_image_of_a_run_its_own_pixels(tmp_path):
    """One thread decodes image after image: each waits for the decode state it takes."""
    pytest.importorskip("nvidia.nvjpeg2k")
    pytest.importorskip("torch")
    images = [RNG.integers(0, 65536, (60, 80), dtype=np.uint16) for _ in range(24)]
    root = _dataset(tmp_path, images, "jp2", _jp2)
    want = np.stack(images)[:, None]
    px = forebay.Pixels(channels=None, dtype=forebay.DType.UINT16)
    pipe = (
        forebay.Pipeline(
            forebay.Plan(forebay.Dataset(root), global_batch_size=6, seed=0),
            forebay.Image(pixels=px, jpeg2000=forebay.On.GPU),
        )
        .transform(forebay.Resize((60, 80)))
        .to_torch("cuda:0")
    )
    for _, (step, b) in zip(range(48), pipe.steps()):
        wrong = (b["image"].cpu().numpy() != want[b["row"]]).any((1, 2, 3))
        assert not wrong.any(), f"step {step}: rows {b['row'][wrong]}"


@pytest.mark.skipif(not GPU, reason="GPU test")
def test_gpu_jpeg2000_leaves_other_layouts_to_the_cpu(tmp_path):
    pytest.importorskip("nvidia.nvjpeg2k")
    pytest.importorskip("torch")
    grey = [RNG.integers(0, 256, (40, 40), dtype=np.uint8) for _ in range(4)]
    root = _dataset(tmp_path, grey, "jp2", _jp2)
    plan = forebay.Plan(forebay.Dataset(root), global_batch_size=4, shuffle=forebay.Shuffle.NONE)
    # An RGB lane: grey JPEG 2000 is repeated into RGB on the CPU.
    pipe = (
        forebay.Pipeline(plan, forebay.Image(jpeg2000=forebay.On.GPU))
        .transform(forebay.Resize((40, 40)))
        .to_torch("cuda:0")
    )
    _, b = next(pipe.steps())
    x = b["image"].cpu().numpy()
    assert np.array_equal(x, np.repeat(np.stack(grey)[:, None], 3, 1)) and int(b["failures"]) == 0


@pytest.mark.skipif(not GPU, reason="GPU test")
@pytest.mark.parametrize("bands", [1, 4])
def test_gpu_tiff_matches_the_cpu_decoder(tmp_path, bands):
    pytest.importorskip("nvidia.nvtiff")
    pytest.importorskip("torch")
    shape = (50, 70) if bands == 1 else (50, 70, 4)
    images = [RNG.integers(0, 65536, shape, dtype=np.uint16) for _ in range(6)]
    root = _dataset(tmp_path, images, "tif", _tiff)
    px = forebay.Pixels(channels=None, dtype=forebay.DType.UINT16)

    def run(tiff, *ops):
        plan = forebay.Plan(
            forebay.Dataset(root), global_batch_size=6, shuffle=forebay.Shuffle.NONE, seed=3
        )
        pipe = (
            forebay.Pipeline(plan, forebay.Image(pixels=px, tiff=tiff))
            .transform(*ops)
            .to_torch("cuda:0")
        )
        _, b = next(pipe.steps())
        gpu = sum(lane.counters().get("gpu_jpeg", 0) for lane in pipe._state["stats"]["lanes"])
        return b["image"].cpu().numpy().astype(np.int64), gpu

    a, _ = run(forebay.On.CPU, forebay.Resize((50, 70)))
    b, gpu = run(forebay.On.GPU, forebay.Resize((50, 70)))
    assert gpu >= 6 and np.array_equal(a, b)
    a, _ = run(forebay.On.CPU, forebay.RandomResizedCrop(32), forebay.HFlip())
    b, _ = run(forebay.On.GPU, forebay.RandomResizedCrop(32), forebay.HFlip())
    assert np.abs(a - b).max() <= 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tiff", [forebay.On.CPU, forebay.On.GPU])
def test_planar_tiffs_read_as_interleaved_ones(tmp_path, device, tiff):
    if device == "cpu" and tiff is forebay.On.GPU:
        pytest.skip("nvTIFF needs a GPU")
    rng = np.random.default_rng(0)
    eight = [rng.integers(0, 256, (24, 32, 3), dtype=np.uint8) for _ in range(4)]
    sixteen = [rng.integers(0, 65536, (24, 32, 3), dtype=np.uint16) for _ in range(4)]
    u16 = forebay.Pixels(channels=None, dtype=forebay.DType.UINT16)
    for name, images, pixels in (("u8", eight, None), ("u16", sixteen, u16)):
        got = {}
        for kind, write in (("planar", _planar_tiff), ("chunky", _tiff)):
            root = tmp_path / name / kind
            root.mkdir(parents=True)
            ds = _dataset(root, images, "tif", write)
            ds = ds if isinstance(ds, forebay.Dataset) else forebay.Dataset(ds)
            plan = forebay.Plan(ds, global_batch_size=4, seed=0, shuffle=forebay.Shuffle.NONE)
            kw = {} if pixels is None else {"pixels": pixels}
            image = forebay.Image(tiff=tiff, **kw)
            pipe = forebay.Pipeline(plan, image).transform(forebay.Resize((24, 32)))
            it = (pipe.to_numpy() if device == "cpu" else pipe.to_torch(device)).steps()
            _, b = next(it)
            it.close()
            assert int(b["failures"]) == 0, pipe.failed_samples()
            v = b["image"]
            got[kind] = np.asarray(v.cpu() if hasattr(v, "cpu") else v)
        assert np.array_equal(got["planar"], got["chunky"]), name


@pytest.mark.parametrize("device", DEVICES)
def test_pixels_geometric_ops_and_normalize_scale(tmp_path, device):
    """Non-RGB8 Pixels columns accept HFlip/RandomCrop with mask followers and raw-DN scale=."""
    rng = np.random.default_rng(7)
    imgs = [rng.integers(500, 3500, (32, 32, 4), dtype=np.uint16) for _ in range(4)]
    masks = [np.zeros((32, 32), dtype=np.uint8) for _ in range(4)]
    for i, m in enumerate(masks):
        m[:, :16] = 1
        imgs[i][:, :16, :] += 1000
    img_paths, msk_paths = [], []
    for i, (im, mk) in enumerate(zip(imgs, masks)):
        ip, mp = tmp_path / f"i{i}.tif", tmp_path / f"m{i}.png"
        _tiff(ip, im)
        from PIL import Image

        Image.fromarray(mk).save(mp)
        img_paths.append(str(ip))
        msk_paths.append(str(mp))
    ds_dir = tmp_path / "ds"
    forebay.index.table(
        str(ds_dir),
        {"image": img_paths, "mask": msk_paths},
        file_columns={"image": forebay.index.File(), "mask": forebay.index.File()},
    )
    ds = forebay.Dataset(str(ds_dir))
    px = forebay.Pixels(channels=None, dtype=forebay.DType.UINT16)
    mean = (2000.0, 2000.0, 2000.0, 2000.0)
    std = (1000.0, 1000.0, 1000.0, 1000.0)
    pipe = (
        forebay.Pipeline(
            forebay.Plan(ds, global_batch_size=4, seed=1, shuffle=forebay.Shuffle.NONE),
            forebay.Image("image", pixels=px),
            forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image"),
        )
        .transform(
            forebay.RandomCrop((24, 24)),
            forebay.HFlip(0.5),
            forebay.Normalize(mean, std, scale=1.0),
        )
    )
    it = (pipe.to_numpy() if device == "cpu" else pipe.to_torch(device)).epoch(0)
    _, b = next(iter(it))
    im_out = np.asarray(b["image"].cpu() if hasattr(b["image"], "cpu") else b["image"])
    mk_out = np.asarray(b["mask"].cpu() if hasattr(b["mask"], "cpu") else b["mask"])
    assert im_out.shape == (4, 4, 24, 24) and im_out.dtype == np.float32
    assert mk_out.shape == (4, 1, 24, 24)
    # Mask foreground matches the +1000 brighter half even after RandomCrop + HFlip.
    fg = im_out[:, 0][mk_out[:, 0] == 1]
    bg = im_out[:, 0][mk_out[:, 0] == 0]
    assert fg.size and bg.size and fg.mean() > bg.mean() + 0.5
