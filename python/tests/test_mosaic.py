"""forebay.mosaic: the Rust draws equal params_reference; forebay.mosaic.apply (images in one kernel through forebay.Kernel, boxes
on the host) equals apply_reference (torch canvases, grid_sample, OpenCV's HSV tables)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from forebay import mosaic as MO  # noqa: E402

S = 96


def batch(n=8, seed=0):
    rng = np.random.default_rng(seed)
    sizes = [(int(rng.integers(S // 2, S + 1)), int(rng.integers(S // 2, S + 1))) for _ in range(n)]
    for i in range(0, n, 3):
        sizes[i] = (S, S)
    images = torch.full((n, 3, S, S), 114, dtype=torch.uint8)
    boxes, cls = [], []
    for i, (h, w) in enumerate(sizes):
        images[i, :, :h, :w] = torch.as_tensor(rng.integers(0, 256, (3, h, w)), dtype=torch.uint8)
        k = int(rng.integers(0, 6))
        x1, y1 = rng.uniform(0, w * 0.7, k), rng.uniform(0, h * 0.7, k)
        b = np.stack(
            [
                x1,
                y1,
                np.minimum(x1 + rng.uniform(4, w * 0.5, k), w),
                np.minimum(y1 + rng.uniform(4, h * 0.5, k), h),
            ],
            1,
        )
        boxes.append(b.astype(np.float32))
        cls.append(rng.integers(0, 80, k).astype(np.int64))
    return images.cuda(), sizes, boxes, cls


SPECS = [
    MO.Mosaic(imgsz=S),
    MO.Mosaic(imgsz=S, hsv=None, fliplr=0.0),
    MO.Mosaic(imgsz=S, p=0.5, degrees=10.0, shear=5.0, translate=0.2, scale=0.3),
]


@pytest.mark.parametrize("m", SPECS)
def test_rust_mosaic_draws_equal_reference(m):
    pos = np.arange(64) * 3 + 1
    a, b = MO.params(m, pos), MO.params_reference(m, pos)
    for k in ("on", "partners", "yc", "xc", "flip"):
        assert np.array_equal(a[k], b[k]), k
    for k in ("M", "scale", "gains"):
        assert np.allclose(a[k], b[k], rtol=1e-12, atol=1e-12), k


@pytest.mark.parametrize("m", SPECS)
def test_rust_mosaic_equals_reference(m):
    for seed in range(3):
        images, sizes, boxes, cls = batch(seed=seed)
        pos = np.arange(8) + 8 * seed
        # (the composition on the same draws; Rust's and Python's draws: the test above)
        ri, rb, rc = MO.apply_reference(images, sizes, boxes, cls, m, pos, draws=MO.params(m, pos))
        gi, gb, gc = MO.apply(images, sizes, boxes, cls, m, pos)
        assert gi.shape == ri.shape and gi.dtype == torch.uint8
        d = (gi.int() - ri.int()).abs()
        # Float32 coordinates: rare values on a rounding boundary differ by 1 before HSV (at most 5e-4 of values
        # over any draw keys), which the HSV round trip can widen by a hue bin on the same values.
        rare = (d > 0).float().mean().item()
        assert rare < 1e-3 and d.float().mean().item() < 0.01, (seed, rare)
        assert d.max().item() <= (1 if m.hsv is None else 16), (seed, d.max().item())
        for x, y, p, q in zip(rb, gb, rc, gc):
            assert torch.equal(p, q)
            assert torch.allclose(x, y, atol=1e-3), (x, y)
