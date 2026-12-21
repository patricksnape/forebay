"""Landmark heatmaps: the Rust executor equals the torch reference; snap=True equals STAR / RwSa's
encoder (data/encoder_default.generate_heatmap, reimplemented here verbatim); contours stretch the
Gaussians along the curve; the peak sits on the point in either coordinate convention."""

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import torch.nn.functional as F  # noqa: E402

import forebay as fb  # noqa: E402
from forebay.heatmap import apply, apply_reference  # noqa: E402


def rwsa_heatmap(points, h=256, w=256, scale=0.25, sigma=1.5):
    """STAR / RwSa encoder_default.generate_heatmap (verbatim logic)."""
    maps = []
    for i in range(len(points)):
        img = np.zeros([h, w], dtype=np.float32)
        pt = copy.deepcopy(points[i])
        pt[0], pt[1] = max(0, min(w - 1, pt[0])), max(0, min(h - 1, pt[1]))
        pt = [float(pt[0]), float(pt[1])]
        tmp = sigma * 3
        ul = [int(pt[0] - tmp), int(pt[1] - tmp)]
        br = [int(pt[0] + tmp + 1), int(pt[1] + tmp + 1)]
        if not (ul[0] > w - 1 or ul[1] > h - 1 or br[0] - 1 < 0 or br[1] - 1 < 0):
            size = 2 * tmp + 1
            x = np.arange(0, size, 1, np.float32)
            y = x[:, None]
            x0 = y0 = size // 2
            g = np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2))
            gx = max(0, -ul[0]), min(br[0], w) - ul[0]
            gy = max(0, -ul[1]), min(br[1], h) - ul[1]
            ix = max(0, ul[0]), min(br[0], w)
            iy = max(0, ul[1]), min(br[1], h)
            img[iy[0] : iy[1], ix[0] : ix[1]] = 255 * g[gy[0] : gy[1], gx[0] : gx[1]]
        maps.append(img)
    m = torch.from_numpy(np.stack(maps) / 255.0).float()[None]
    return F.interpolate(
        m, size=(int(w * scale), int(h * scale)), mode="bilinear", align_corners=False
    )[0]


def test_snap_equals_rwsa_encoder():
    rng = np.random.default_rng(0)
    pts = np.concatenate(
        [rng.uniform(-10, 266, (300, 2)), [[0, 0], [255, 255], [2.3, 4.7]]]
    ).astype(np.float32)
    got = apply(torch.as_tensor(pts, device="cuda")[None], fb.Heatmaps(snap=True), 256, 256)[
        0
    ].cpu()
    assert torch.allclose(got, rwsa_heatmap(pts), atol=1e-7, rtol=0)


CONTOURS = ((False, (0, 1, 2, 3, 4)), (True, (5, 6, 7, 8)))


@pytest.mark.parametrize(
    ("hm", "coords"),
    [
        (fb.Heatmaps(), fb.Coords.INDEX),
        (fb.Heatmaps(snap=True), fb.Coords.INDEX),
        (fb.Heatmaps(), fb.Coords.CONTINUOUS),
        (fb.Heatmaps(sigma=2.0, stride=2, along=0.7, contours=CONTOURS), fb.Coords.INDEX),
        (fb.Heatmaps(along=1.0, contours=CONTOURS, snap=True), fb.Coords.INDEX),
    ],
)
def test_executor_equals_reference(hm, coords):
    rng = np.random.default_rng(1)
    pts = torch.as_tensor(
        rng.uniform(-5, 133, (3, 2, 10, 2)), dtype=torch.float32, device="cuda"
    )  # (clips)
    got = apply(pts, hm, 128, 96, coords)
    ref = apply_reference(pts, hm, 128, 96, coords)
    assert got.shape == (3, 2, 10, 128 // hm.stride, 96 // hm.stride)
    assert (got - ref).abs().max() < 2e-4  # (float32 rounding of the covariance terms)


def test_peak_on_the_point():
    for coords, h in ((fb.Coords.INDEX, 0.0), (fb.Coords.CONTINUOUS, 0.5)):
        hm = fb.Heatmaps(stride=1)
        out = apply(torch.tensor([[[40.0 + h, 17.0 + h]]], device="cuda"), hm, 64, 64, coords)[0, 0]
        y, x = divmod(int(out.argmax()), 64)
        assert (x, y) == (40, 17) and abs(float(out.max()) - 1.0) < 1e-6


def test_contour_stretches_along_the_tangent():
    """Points on a horizontal line: their maps are elongated in x (the ridge), not in y."""
    xs = np.arange(20, 117, 12, dtype=np.float32)
    pts = torch.as_tensor(np.stack([xs, np.full_like(xs, 64)], -1), device="cuda")[None]
    hm = fb.Heatmaps(stride=1, along=1.0, contours=((False, tuple(range(len(xs)))),))
    maps = apply(pts, hm, 128, 128)[0]
    iso = apply(pts, fb.Heatmaps(stride=1), 128, 128)[0]
    assert float(maps.amax(0)[64, 24:100].min()) > 0.5, (
        "neighbours merge into a ridge along the contour"
    )
    assert float(iso.amax(0)[64, 24:100].min()) < 0.01, "isotropic points stay separate"
    x = int(xs[5])  # one interior point: across the contour its own profile keeps sigma
    assert torch.allclose(maps[5, 50:79, x], iso[5, 50:79, x], atol=1e-6), (
        "across the contour: sigma unchanged"
    )
