"""Landmarks stay on their pixels: a blob centred on a pixel, carried with its point, lands where
the transformed point says, for pixel-index points ("points_index": an integer is a pixel centre, as
300W / WFLW / STAR store them) and continuous points ("points": centres at +0.5), through flips,
crops and affines; the Rust executor and the torch reference alike; crop_points as the lanes use
it."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import forebay as fb  # noqa: E402
import forebay.geometric as G  # noqa: E402

H, W = 120, 160
OPS = {
    "hflip": (G.HFlip(1.0),),
    "vflip": (G.VFlip(1.0),),
    "zoom crop": (
        G.RandomScale((2**0.6, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        G.RandomCrop((96, 128)),
    ),
    "crop + hflip": (
        G.RandomScale((2**0.6, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        G.RandomCrop((96, 128)),
        G.HFlip(1.0),
    ),
    "shrink crop": (
        G.RandomScale((2**-0.6, 2**-0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        G.RandomCrop((48, 64)),
    ),
    "affine": (G.RandomAffine(degrees=(17, 17), scale=(1.1, 1.1), translate=(0.0, 0.0), p=1.0),),
}


def landed(img):
    o = img[0, 0].clamp(min=0)
    yy, xx = torch.meshgrid(
        torch.arange(o.shape[0], device=o.device),
        torch.arange(o.shape[1], device=o.device),
        indexing="ij",
    )
    # Index coordinates.
    return float((o * xx).sum() / o.sum()), float((o * yy).sum() / o.sum())


@pytest.mark.parametrize("name", list(OPS))
@pytest.mark.parametrize("role", [fb.Role.POINTS_INDEX, fb.Role.POINTS])
@pytest.mark.parametrize("native", [True, False])
def test_point_lands_on_its_pixel(name, role, native):
    apply = G.apply if native else G.apply_reference
    for x, y in ((60, 50), (80, 60), (95, 70)):
        # A smooth blob, not an impulse: an impulse's centroid does not track an upscale exactly.
        yy, xx = torch.meshgrid(
            torch.arange(H, device="cuda", dtype=torch.float32),
            torch.arange(W, device="cuda", dtype=torch.float32),
            indexing="ij",
        )
        img = torch.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 3.0**2))[None, None]
        h = 0.0 if role is fb.Role.POINTS_INDEX else 0.5
        pts = torch.tensor([[[x + h, y + h]]], device="cuda")
        out = apply(
            {"img": img, "pts": pts, "draw": np.arange(1)},
            OPS[name],
            {"img": fb.Role.IMAGE, "pts": role},
        )
        o = out["img"][0, 0]
        if (
            o.sum() < 0.5
            or o[0].max() > 1e-3
            or o[-1].max() > 1e-3
            or o[:, 0].max() > 1e-3
            or o[:, -1].max() > 1e-3
        ):
            # Cut by the output's border: no clean centroid.
            continue
        px, py = landed(out["img"])
        p = out["pts"][0, 0].cpu().numpy() - h
        assert abs(p[0] - px) < 0.02 and abs(p[1] - py) < 0.02, (name, role, (x, y), p, (px, py))


def test_crop_points_matches_the_crop():
    """A lane crop (x0, y0, side) in continuous source coordinates: pixel-index points map so that a
    pixel centre lands on its output pixel centre."""
    crop = np.array([[10.0, 20.0, 64.0]])
    # the source pixel whose centre is the crop's first output pixel centre (scale 4: out 256)
    k = 256 / 64.0
    src_centre_cont = 10.0 + 0.5 / k
    p = G.crop_points(
        np.array([[[src_centre_cont - 0.5, 20.0 + 0.5 / k - 0.5]]]),
        crop,
        256,
        coords=fb.Coords.INDEX,
    )
    assert np.allclose(p, 0.0, atol=1e-9)
    q = G.crop_points(
        np.array([[[src_centre_cont, 20.0 + 0.5 / k]]]), crop, 256, coords=fb.Coords.CONTINUOUS
    )
    assert np.allclose(q, 0.5, atol=1e-9)
