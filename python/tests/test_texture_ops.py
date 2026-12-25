"""The texture ops beyond torchvision's (STAR / RwSa's set, as general ops): BoxBlur, RandomNoise,
RandomGamma with ranges, Occlude with fractional / centred boxes and a constant fill, Normalize's
BGR output. Fused kernels == the torch reference on the same draws; BoxBlur == cv2.blur; the draw
distributions as specified; Rust draws == Python draws."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torchvision")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import forebay as fb  # noqa: E402
from forebay import augment as A  # noqa: E402

RWSA = fb.Occlude(
    0.4, count=(1, 1), size=(0.1, 0.4), relative=True, aspect_jitter=0.1, centered=True, fill=0
)
CASES = {
    "box_blur": [fb.BoxBlur((0.0, 9.0), p=0.8)],
    "noise_uniform": [fb.RandomNoise((0.0, 0.5), p=0.7)],
    "noise_normal": [fb.RandomNoise((0.0, 0.2), p=0.7, dist=fb.Dist.NORMAL)],
    "gamma_ranges": [fb.RandomGamma(((0.25, 1.0), (1.0, 4.0)), p=0.8)],
    "bgr": [fb.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), bgr=True)],
    "occlude_rwsa": [fb.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), RWSA],
    "occlude_px_jitter": [
        fb.Occlude(1.0, count=(1, 3), size=(5, 20), aspect_jitter=3, fill=(255, 0, 0))
    ],
    "rwsa_texture": [
        fb.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((48, 64)),
        fb.RandomGrayscale(0.2),
        fb.RandomGamma(((0.25, 1.0), (1.0, 4.0)), p=0.2),
        fb.BoxBlur((0.0, 3.2), p=0.3),
        fb.RandomNoise((0.0, 0.5), p=0.2),
        fb.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), bgr=True),
        RWSA,
    ],
    "noise_no_blur_bgr": [
        fb.RandomNoise((0.1, 0.5), p=1.0),
        fb.Normalize(bgr=True),
        fb.RandomErasing(0.5, mode=fb.EraseMode.PIXEL),
    ],
}


def images(n=12, h=67, w=91, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n, 3, h, w), generator=g, dtype=torch.uint8).cuda()


@pytest.mark.parametrize("name", list(CASES))
def test_fused_equals_reference(name):
    ops = CASES[name]
    x = images()
    pos = np.arange(40, 40 + len(x))
    out, ref = A.fused(x, ops, pos), A.reference(x, ops, pos)
    assert out.shape == ref.shape
    err = (out - ref).abs().max().item()
    assert err < 2e-4, f"{name}: max |fused - reference| = {err}"


def test_video_clips_share_draws():
    x = images(n=8).view(4, 2, 3, 67, 91)
    ops = CASES["rwsa_texture"][1:]
    out = A.fused(x, ops, np.arange(4))
    ref = A.reference(x.reshape(8, 3, 67, 91), ops, np.arange(4), frames=2)
    assert (out.reshape(8, *out.shape[2:]) - ref).abs().max() < 2e-4


def test_box_blur_equals_cv2():
    cv2 = pytest.importorskip("cv2")
    x = images(n=1)[0]
    img = x.permute(1, 2, 0).cpu().numpy().astype(np.float32) / 255
    for k in (2, 3, 4, 7, 12):
        # BORDER_DEFAULT = reflect-101.
        ref = cv2.blur(img, (k, k))
        got = A._box_blur_reference(x.float() / 255, k).permute(1, 2, 0).cpu().numpy()
        assert np.abs(got - ref).max() < 1e-5, k


def test_draws_native_equal_python():
    for name in (
        "box_blur",
        "noise_uniform",
        "gamma_ranges",
        "occlude_rwsa",
        "occlude_px_jitter",
        "rwsa_texture",
    ):
        ops = CASES[name]
        pos = np.arange(1000)
        a, b = A.params(ops, pos, 256, 256), A.params_reference(ops, pos, 256, 256)
        for k in ("gamma", "blur_on", "ksize", "noise_alpha", "noise_key", "occlude"):
            assert np.allclose(np.asarray(a[k]), np.asarray(b[k])), (name, k)


def test_distributions():
    pos = np.arange(20000)
    pr = A.params(
        [
            fb.RandomGamma(((0.25, 1.0), (1.0, 4.0)), p=0.2),
            fb.BoxBlur((0.0, 12.8), p=0.3),
            fb.RandomNoise((0.0, 0.5), p=0.2),
            RWSA,
        ],
        pos,
        256,
        256,
    )
    g = pr["gamma"][pr["gamma"] != 1.0]
    assert abs(len(g) / len(pos) - 0.2) < 0.01 and abs((g < 1).mean() - 0.5) < 0.03
    assert g.min() >= 0.25 and g.max() <= 4.0
    k = pr["ksize"][pr["blur_on"]]
    # RwSa: int(256 * 0.05 * u), applied when > 1: k uniform on 2..12
    assert k.min() == 2 and k.max() == 12 and abs(pr["blur_on"].mean() - 0.3 * 10.8 / 12.8) < 0.015
    a = pr["noise_alpha"][pr["noise_alpha"] > 0]
    assert abs(len(a) / len(pos) - 0.2) < 0.01 and a.max() <= 0.5
    bx = pr["occlude"][:, 0]
    on = bx[:, 2] > 0
    assert abs(on.mean() - 0.4) < 0.015
    h, w = bx[on, 2] / 256, bx[on, 3] / 256
    # Sides are floored to whole pixels.
    assert h.min() >= 0.1 - 1 / 256 and h.max() < 0.4
    # The width is the height plus up to aspect_jitter (0.1).
    assert np.abs(w - h).max() <= 0.1 + 1 / 256


def test_bgr_reverses_channels():
    x = images(n=2)
    pos = np.arange(2)
    a = A.fused(x, [fb.Normalize()], pos)
    b = A.fused(x, [fb.Normalize(bgr=True)], pos)
    assert torch.equal(a.flip(1), b)
