"""WebP, TIFF and JPEG 2000 through the image lane.

They are indexed, recognised, and decoded exactly when stored losslessly."""

import os

import numpy as np
import pytest

import forebay

PIL = pytest.importorskip("PIL.Image")

# (extension, Pillow save arguments) of lossless encodings, and the codec each is recorded as.
FORMATS = {
    "webp": ({"lossless": True}, forebay.Codec.WEBP),
    "tif": ({"compression": "tiff_deflate"}, forebay.Codec.TIFF),
    "jp2": ({"irreversible": False}, forebay.Codec.JPEG2000),
}


def _images(n=8, h=48, w=64):
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:h, 0:w]
    return [
        np.stack([x * 4 % 256, y * 5 % 256, (x + y + 9 * i) % 256], -1).astype(np.uint8)
        + rng.integers(0, 3, (h, w, 3), dtype=np.uint8)
        for i in range(n)
    ]


def _dataset(tmp_path, ext, images, save=None):
    d = tmp_path / ext / "a"
    d.mkdir(parents=True)
    kw = FORMATS[ext][0] if save is None else save
    for i, a in enumerate(images):
        PIL.fromarray(a).save(d / f"{i:02d}.{ext}", **kw)
    root = str(tmp_path / f"{ext}_ds")
    forebay.index.files(
        root, str(tmp_path / ext / "**" / f"*.{ext}"), fields_from_path=forebay.index.IMAGE_FOLDER
    )
    return root


def _decode(root, device, n):
    plan = forebay.Plan(forebay.Dataset(root), global_batch_size=n, shuffle=forebay.Shuffle.NONE)
    h, w = 48, 64
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((h, w)))
    out = pipe.to_torch(device) if device != "cpu" else pipe.to_numpy()
    _, b = next(out.steps())
    x = b["image"]
    x = x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)
    return x.transpose(0, 2, 3, 1)


@pytest.mark.parametrize("ext", sorted(FORMATS))
def test_lossless_formats_decode_exactly_on_the_cpu(tmp_path, ext):
    images = _images()
    root = _dataset(tmp_path, ext, images)
    kinds = forebay.kinds.kinds(forebay.Dataset(root))
    assert kinds["image"].codec == FORMATS[ext][1]
    got = _decode(root, "cpu", len(images))
    assert np.array_equal(got, np.stack(images))


@pytest.mark.skipif(not os.environ.get("FOREBAY_GPU_TESTS"), reason="GPU test")
@pytest.mark.parametrize("ext", sorted(FORMATS))
def test_lossless_formats_decode_exactly_on_the_gpu(tmp_path, ext):
    pytest.importorskip("torch")
    images = _images()
    root = _dataset(tmp_path, ext, images)
    assert np.array_equal(_decode(root, "cuda:0", len(images)), np.stack(images))


def test_sizes_come_from_the_headers(tmp_path):
    images = _images(n=1, h=30, w=41)
    for ext in FORMATS:
        _dataset(tmp_path, ext, images)
        path = next((tmp_path / ext / "a").iterdir())
        assert forebay._forebay.image_size(path.read_bytes()) == (41, 30)


def test_sixteen_bit_and_grey_tiffs_decode_as_8_bit_rgb(tmp_path):
    grey16 = np.arange(48 * 64, dtype=np.uint16).reshape(48, 64) * 21
    d = tmp_path / "g" / "a"
    d.mkdir(parents=True)
    PIL.fromarray(grey16).save(d / "00.tif")
    PIL.fromarray((grey16 >> 8).astype(np.uint8)).save(d / "01.tif")
    root = str(tmp_path / "g_ds")
    forebay.index.files(
        root, str(tmp_path / "g" / "**" / "*.tif"), fields_from_path=forebay.index.IMAGE_FOLDER
    )
    got = _decode(root, "cpu", 2)
    want = np.repeat((grey16 >> 8).astype(np.uint8)[..., None], 3, -1)
    assert np.array_equal(got[0], want) and np.array_equal(got[1], want)


def test_a_batch_larger_than_the_read_arena_does_not_stall(tmp_path):
    """A batch's reads stay resident until it decodes: the arena holds them however small it is."""
    rng = np.random.default_rng(1)
    d = tmp_path / "big" / "a"
    d.mkdir(parents=True)
    # Noise: ~0.8 MB each, incompressible.
    for i in range(8):
        PIL.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)).save(d / f"{i}.png")
    root = str(tmp_path / "big_ds")
    forebay.index.files(
        root, str(tmp_path / "big" / "**" / "*.png"), fields_from_path=forebay.index.IMAGE_FOLDER
    )
    plan = forebay.Plan(forebay.Dataset(root), global_batch_size=8, seed=0)
    tuning = forebay.Tuning(io=forebay.tuning.IO(read_arena_mb=1))
    pipe = (
        forebay.Pipeline(plan, forebay.Image())
        .transform(forebay.RandomResizedCrop(32))
        .to_numpy(tuning=tuning)
    )
    it = pipe.steps()
    for _ in range(3):
        _, b = next(it)
        assert b["image"].shape == (8, 3, 32, 32)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not os.environ.get("FOREBAY_GPU_TESTS"), reason="GPU test"),
        ),
    ],
)
def test_cmyk_jpegs_decode_as_pillow_converts_them(tmp_path, device):
    d = tmp_path / "c" / "a"
    d.mkdir(parents=True)
    y, x = np.mgrid[0:48, 0:64]
    ink = np.stack([x * 4, y * 5, 255 - x * 3, y * 3], -1).astype(np.uint8)
    PIL.fromarray(ink, "CMYK").save(d / "0.jpg", quality=95, subsampling=0)
    PIL.fromarray(ink[..., :3]).save(d / "1.jpg", quality=95, subsampling=0)
    want = [np.asarray(PIL.open(d / f"{i}.jpg").convert("RGB")) for i in range(2)]
    ix = forebay.index.files(tmp_path / "ds", d / "*.jpg")
    got = _decode(str(tmp_path / "ds"), device, 2)
    assert ix.rows == 2 and np.abs(got.astype(int) - np.stack(want).astype(int)).max() <= 3
