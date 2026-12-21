"""forebay.Image(jpeg=forebay.Jpeg.HARDWARE): batched nvJPEG workers.

They use the GPU's JPEG engine, or GPU-hybrid batched decode on GPUs without one, and share the
decode queue with the CPU threads. GPU part: FOREBAY_GPU_TESTS=1 and an NVIDIA GPU."""

import os

import numpy as np
import pytest

import forebay as fb
from forebay import _forebay

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA platform (not macOS)",
)

# A placeholder source: the checks here read no data.
_UNREAD = fb.Dataset(os.path.dirname(os.path.abspath(__file__)))


def test_hardware_needs_gpu_resize():
    with pytest.raises(ValueError, match="resize"):
        fb.Pipeline(
            fb.Plan(_UNREAD), fb.Image(jpeg=fb.Jpeg.HARDWARE, resize_on=fb.ResizeOn.CPU)
        ).transform(fb.RandomResizedCrop(64), fb.HFlip())
    with pytest.raises(
        TypeError, match="forebay.Jpeg.HARDWARE"
    ):  # (strings rejected, naming the members)
        fb.Pipeline(fb.Plan(_UNREAD), fb.Image(jpeg="nvjpeg")).transform(
            fb.RandomResizedCrop(64), fb.HFlip()
        )


def _folder(tmp_path, n=48):
    """Baseline 4:2:0 / 4:4:4 / grey JPEGs and every 8th progressive.

    The hardware engine leaves progressive JPEGs to the CPU."""
    from PIL import Image

    rng = np.random.default_rng(0)
    img = tmp_path / "img" / "a"
    img.mkdir(parents=True)
    for i in range(n):
        h, w = int(rng.integers(96, 200)), int(rng.integers(96, 200))
        y, x = np.mgrid[0:h, 0:w]
        a = np.stack([(x * 255 // w), (y * 255 // h), ((x + y + 37 * i) % 256)], -1).astype(
            np.uint8
        )
        im = Image.fromarray(a)
        kw = dict(quality=90, subsampling=0 if i % 3 == 1 else 2)
        if i % 3 == 2:
            im, kw = im.convert("L"), dict(quality=90)
        if i % 8 == 7:
            kw["progressive"] = True
        im.save(img / f"{i:03d}.jpg", **kw)
    root = str(tmp_path / "ds")
    os.makedirs(root)
    fb.index.files(root, str(tmp_path / "img" / "**" / "*.jpg"))
    return root


def _batches(root, jpeg, steps=3, share=0.25, image=None):
    import torch

    tuning = fb.Tuning(loader=fb.tuning.Loader(threads=2), image=image or fb.tuning.Image())
    p = (
        fb.Pipeline(
            fb.Plan(fb.Dataset(root), global_batch_size=16, seed=3, shuffle=fb.Shuffle.NONE),
            fb.Image(jpeg=jpeg, jpeg_share=share, resize_on=fb.ResizeOn.GPU),
        )
        .transform(fb.RandomResizedCrop(64), fb.HFlip())
        .to_torch("cuda:0", tuning=tuning)
    )
    it = iter(p)
    out = []
    for i, (_, b) in enumerate(it):
        out.append(b["image"].to(torch.int16).cpu().numpy())
        if i + 1 == steps:
            break
    r = p.explain(print_report=False)
    it.close()
    return np.concatenate(out), r


@gpu
def test_hardware_exactly_reproducible(tmp_path):
    """Items go to the engine or the CPU threads by a hash of their stream position.

    Every image always takes the same path, so two runs are identical."""
    pytest.importorskip("torch")
    root = _folder(tmp_path)
    a, _ = _batches(root, fb.Jpeg.HARDWARE)
    b, r = _batches(root, fb.Jpeg.HARDWARE)
    assert np.array_equal(a, b)
    assert r.hw_jpeg is not None and r.hw_jpeg.decoded > 0


@gpu
def test_share_zero_is_cpu_decode(tmp_path):
    pytest.importorskip("torch")
    root = _folder(tmp_path)
    a, _ = _batches(root, fb.Jpeg.CPU)
    b, _ = _batches(root, fb.Jpeg.HARDWARE, share=0.0)
    assert np.array_equal(a, b)


@gpu
def test_share_one_matches_gpu_decode(tmp_path):
    """Everything to the engine: as jpeg=fb.Jpeg.GPU, pixels within IDCT rounding.

    jpeg=fb.Jpeg.GPU is whole-image nvJPEG + the same planes -> RGB and crop kernels. The
    progressive JPEGs are the exception: the engine leaves them to the CPU decoder."""
    pytest.importorskip("torch")
    root = _folder(tmp_path)
    a, _ = _batches(root, fb.Jpeg.GPU)
    b, r = _batches(root, fb.Jpeg.HARDWARE, share=1.0)
    rows = [i for i in range(len(a)) if i % 48 % 8 != 7]  # (storage order: shuffle=fb.Shuffle.NONE)
    d = np.abs(a[rows] - b[rows])
    assert d.max() <= 8 and d.mean() < 0.5
    done, total = r.hw_jpeg.decoded, r.hw_jpeg.jpegs
    # (lookahead decodes past the 3 batches read) every 8th image is progressive: CPU fallback
    assert total > 0 and 0 < done <= total * 7 / 8 + 1


def test_gpu_huffman_gives_the_same_pixels(tmp_path):
    """The Huffman decode on the GPU (every image above 0 pixels) or the threads: same batches."""
    pytest.importorskip("torch")
    root = _folder(tmp_path)
    a, _ = _batches(root, fb.Jpeg.GPU)
    b, _ = _batches(root, fb.Jpeg.GPU, image=fb.tuning.Image(gpu_huffman_px=0))
    assert np.array_equal(a, b)


def test_nvjpeg_path_finds_cuda13_wheel_layout(tmp_path, monkeypatch):
    """CUDA 13 wheels share nvidia/cu13/lib (Windows: bin/x86_64; nvidia-nvjpeg 13.x goes there)."""
    import importlib.util
    import types

    import sys

    win = sys.platform == "win32"
    lib = tmp_path / "cu13" / ("bin/x86_64" if win else "lib")
    lib.mkdir(parents=True)
    name = "nvjpeg64_13.dll" if win else "libnvjpeg.so.13"
    (lib / name).write_bytes(b"")
    real = importlib.util.find_spec

    def find(name, *a):
        if name == "nvidia.nvjpeg":
            return None
        if name == "nvidia.cu13":
            return types.SimpleNamespace(submodule_search_locations=[str(tmp_path / "cu13")])
        return real(name, *a)

    monkeypatch.setattr(importlib.util, "find_spec", find)
    assert fb._nvjpeg_path() == str(lib / name)


@gpu
def test_batched_ycc_matches_per_image():
    """jpeg_ycc_to_rgb_batch == jpeg_ycc_to_rgb per image.

    The batch is one launch over a table of images of mixed sizes and layouts."""
    torch = pytest.importorskip("torch")
    triton = pytest.importorskip("triton")
    from forebay.kernels.jpeg import jpeg_ycc_to_rgb, jpeg_ycc_to_rgb_batch

    g = torch.Generator(device="cuda").manual_seed(1)
    items = [
        (203, 151, 2, 2, 0),
        (96, 140, 2, 1, 0),
        (333, 77, 1, 1, 0),
        (64, 64, 1, 1, 1),
        (17, 9, 2, 2, 0),
    ]
    t64, t32, ref, got = [], [], [], []
    keep = []
    for w, h, hs, vs, gray in items:
        cw, ch = (w + hs - 1) // hs, (h + vs - 1) // vs
        y = torch.randint(0, 256, (w * h,), dtype=torch.uint8, device="cuda", generator=g)
        cb = torch.randint(0, 256, (cw * ch,), dtype=torch.uint8, device="cuda", generator=g)
        cr = torch.randint(0, 256, (cw * ch,), dtype=torch.uint8, device="cuda", generator=g)
        a = torch.empty(w * h * 3, dtype=torch.uint8, device="cuda")
        b = torch.empty(w * h * 3, dtype=torch.uint8, device="cuda")
        jpeg_ycc_to_rgb[(triton.cdiv(w * h, 256),)](
            y, w, cb, cr, cw, cw, ch, hs, vs, gray, a, w, h, BLOCK=256
        )
        t64 += [y.data_ptr(), cb.data_ptr(), cr.data_ptr(), b.data_ptr()]
        t32 += [w, h, cw, ch, hs, vs, gray, 0]
        ref.append(a)
        got.append(b)
        keep += [y, cb, cr]
    T64 = torch.tensor(t64, dtype=torch.int64, device="cuda")
    T32 = torch.tensor(t32, dtype=torch.int32, device="cuda")
    big = max(w * h for w, h, *_ in items)
    jpeg_ycc_to_rgb_batch[(len(items), triton.cdiv(big, 256))](T64, T32, BLOCK=256)
    for a, b in zip(ref, got):
        assert torch.equal(a, b)
