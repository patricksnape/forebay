""".image(jpeg="hardware"): batched nvJPEG workers (the GPU's JPEG engine, or GPU-hybrid batched decode on GPUs
without one) sharing the decode queue with the CPU threads. GPU part: FOREBAY_GPU_TESTS=1 and a CUDA build."""
import os

import numpy as np
import pytest

import forebay as fb
from forebay import _forebay

gpu = pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
                         reason="needs FOREBAY_GPU_TESTS=1 and a CUDA build of forebay")


def test_hardware_needs_gpu_resize():
    with pytest.raises(ValueError, match="resize"):
        fb.Pipeline(fb.Plan(None)).image(size=64, jpeg="hardware", resize="cpu")
    with pytest.raises(ValueError, match="hardware"):
        fb.Pipeline(fb.Plan(None)).image(size=64, jpeg="nvjpeg")


def _folder(tmp_path, n=48):
    """Baseline 4:2:0 / 4:4:4 / grey JPEGs and every 8th progressive (which the hardware engine leaves to the CPU)."""
    from PIL import Image

    from forebay.tools.index_files import index_files

    rng = np.random.default_rng(0)
    img = tmp_path / "img" / "a"
    img.mkdir(parents=True)
    for i in range(n):
        h, w = int(rng.integers(96, 200)), int(rng.integers(96, 200))
        y, x = np.mgrid[0:h, 0:w]
        a = np.stack([(x * 255 // w), (y * 255 // h), ((x + y + 37 * i) % 256)], -1).astype(np.uint8)
        im = Image.fromarray(a)
        kw = dict(quality=90, subsampling=0 if i % 3 == 1 else 2)
        if i % 3 == 2:
            im, kw = im.convert("L"), dict(quality=90)
        if i % 8 == 7:
            kw["progressive"] = True
        im.save(img / f"{i:03d}.jpg", **kw)
    root = str(tmp_path / "ds")
    os.makedirs(root)
    index_files(root, str(tmp_path / "img" / "**" / "*.jpg"))
    return root


def _batches(root, jpeg, steps=3):
    import torch

    p = (fb.Pipeline(fb.Plan(fb.Dataset(root), batch=16, seed=3, shuffle="none"))
         .image(size=64, jpeg=jpeg, resize="gpu").to_torch("cuda:0", threads=2))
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
def test_hardware_matches_gpu_decode(tmp_path):
    pytest.importorskip("torch")
    root = _folder(tmp_path)
    a, _ = _batches(root, "gpu")
    b, r = _batches(root, "hardware")
    # Both decode the whole image with nvJPEG (IDCT within a few levels of each other) and share the
    # planes -> RGB and crop kernels: the same crops, pixels within IDCT rounding.
    d = np.abs(a - b)
    assert d.max() <= 8 and d.mean() < 0.5
    line = next(s for s in r["summary"] if s.startswith("batched JPEG decode:"))
    assert "hardware JPEG engine" in line or "GPU-hybrid" in line


@gpu
def test_hardware_deterministic_across_runs(tmp_path):
    """Which of the batched workers and the CPU threads takes an image depends on timing; both decode
    the whole image and the kernel cuts the crop, so runs agree within IDCT rounding."""
    pytest.importorskip("torch")
    root = _folder(tmp_path)
    a, _ = _batches(root, "hardware")
    b, _ = _batches(root, "hardware")
    d = np.abs(a - b)
    assert d.max() <= 8 and d.mean() < 0.5


@gpu
def test_hardware_leaves_progressive_to_cpu(tmp_path):
    pytest.importorskip("torch")
    root = _folder(tmp_path)
    _, r = _batches(root, "hardware")
    line = next(s for s in r["summary"] if s.startswith("batched JPEG decode:"))
    done, total = (int(v) for v in line.split(":")[1].split(" JPEGs")[0].split(" of "))
    # (lookahead decodes past the 3 batches read) every 8th image is progressive: the decode threads take it
    assert total > 0 and 0 < done <= total * 7 / 8 + 1
