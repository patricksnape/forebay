"""forebay.augment: the fused Triton kernels against torchvision op by op (reference) with the
same keyed draws, per op and fused together; determinism; video (one draw per clip)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torchvision")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import forebay as fb  # noqa: E402
from forebay import augment as A  # noqa: E402

DEV = "cuda:0"


def images(n=12, h=67, w=91, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 256, (n, 3, h, w), generator=g, dtype=torch.uint8)
    # Flat-ish regions: equal channels (hue's maxc == minc branch).
    x[: n // 3] = x[: n // 3] // 4 * 4
    x[0, :, :10] = 128
    return x.to(DEV)


CASES = {
    "brightness": [fb.ColorJitter(brightness=0.6)],
    "contrast": [fb.ColorJitter(contrast=0.6)],
    "saturation": [fb.ColorJitter(saturation=0.8)],
    "hue": [fb.ColorJitter(hue=0.5)],
    "jitter_random_order": [fb.ColorJitter(0.4, 0.4, 0.4, 0.1, p=0.8)],
    "jitter_fixed_order": [fb.ColorJitter(0.4, 0.4, 0.4, 0.1, random_order=False)],
    "grayscale": [fb.RandomGrayscale(0.5)],
    "one_channel": [fb.Grayscale()],
    "one_channel_chain": [
        fb.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((48, 64)),
        fb.ColorJitter(0.4, 0.4, 0.4, 0.1),
        fb.Grayscale(),
        fb.Normalize((0.5,), (0.25,)),
        fb.RandomErasing(0.9, mode=fb.EraseMode.RAND),
    ],
    "one_channel_blur": [
        fb.GaussianBlur(7, sigma=(0.1, 2.0), p=0.5),
        fb.RandomNoise((0, 0.2), p=0.9, dist=fb.Dist.NORMAL),
        fb.Grayscale(),
        fb.Normalize((0.5,), (0.25,)),
        fb.RandomErasing(0.9, mode=fb.EraseMode.PIXEL),
    ],
    "one_channel_occlude": [
        fb.Grayscale(),
        fb.Normalize((0.5,), (0.25,)),
        fb.Occlude(0.9, count=(1, 2), size=(8, 20)),
    ],
    "one_channel_occlude_fill": [
        fb.Grayscale(),
        fb.Normalize((0.5,), (0.25,)),
        fb.Occlude(0.9, count=(1, 2), size=(8, 20), fill=128),
    ],
    "gamma": [fb.RandomGamma((0.5, 2.0), p=0.7)],
    "blur": [fb.GaussianBlur(9, sigma=(0.1, 2.0), p=0.6)],
    "solarize": [fb.RandomSolarize(128, p=0.6)],
    "solarize_every_value": [fb.RandomSolarize(0, p=0.6)],
    "normalize": [fb.Normalize()],
    "erasing": [fb.RandomErasing(0.9, value=(0.1, 0.2, 0.3))],
    "geometric": [
        fb.RandomScale((2**-0.2, 2**0.4), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((48, 64)),
        fb.HFlip(0.5),
        fb.VFlip(0.3),
    ],
    "simclr": [
        fb.RandomScale((1.0, 2**0.5), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((48, 64)),
        fb.HFlip(0.5),
        fb.ColorJitter(0.8, 0.8, 0.8, 0.2, p=0.8),
        fb.RandomGrayscale(0.2),
        fb.GaussianBlur(7, sigma=(0.1, 2.0), p=0.5),
        fb.Normalize(),
        fb.RandomErasing(0.5),
    ],
    "all_no_blur": [
        fb.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((48, 64)),
        fb.HFlip(0.5),
        fb.ColorJitter(0.4, 0.4, 0.4, 0.1),
        fb.RandomGrayscale(0.2),
        fb.RandomGamma(),
        fb.Normalize(),
        fb.RandomErasing(0.5),
    ],
}


#: Chains whose float rounding adds up.
LONG = ("simclr", "all_no_blur", "one_channel_chain", "one_channel_blur")


@pytest.mark.parametrize("name", list(CASES))
def test_fused_matches_torchvision(name):
    ops = CASES[name]
    x = images()
    pos = np.arange(100, 100 + len(x))
    ref = A.reference(x, ops, pos)
    out = A.fused(x, ops, pos)
    assert out.shape == ref.shape and out.dtype == torch.float32
    err = (out - ref).abs().max().item()
    # Float rounding only (measured: 0..1e-6 per op, 1e-5 resample, 7e-5 whole chains).
    tol = 2e-4 if name in LONG else 5e-5 if name == "geometric" else 5e-6
    assert err < tol, f"{name}: max |fused - torchvision| = {err}"


def test_draws_vary_and_are_keyed():
    ops = [
        fb.ColorJitter(0.4, 0.4, 0.4, 0.1, p=0.8),
        fb.RandomGrayscale(0.3),
        fb.RandomErasing(0.5),
    ]
    p1 = A.params(ops, np.arange(64), 32, 32)
    p2 = A.params(ops, np.arange(32, 96), 32, 32)
    # Keyed by draw key.
    assert np.array_equal(p1["cj_factors"][32:], p2["cj_factors"][:32])
    assert np.array_equal(p1["erase"][32:], p2["erase"][:32])
    assert len({tuple(o) for o in p1["cj_order"]}) > 5
    assert 0 < p1["gray"].mean() < 1 and 0 < (p1["erase"][:, 2] > 0).mean() < 1


def test_deterministic_and_dtype():
    ops = CASES["simclr"]
    x = images(16, 80, 100, seed=1)
    pos = np.arange(16)
    a, b = A.fused(x, ops, pos), A.fused(x, ops, pos)
    assert torch.equal(a, b)
    h = A.fused(x, ops, pos, dtype=torch.bfloat16)
    assert h.dtype == torch.bfloat16 and (h.float() - a).abs().max().item() < 0.05


def test_video_one_draw_per_clip():
    ops = [
        fb.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((40, 56)),
        fb.HFlip(0.5),
        fb.ColorJitter(0.5, 0.5, 0.5, 0.2),
        fb.Normalize(),
    ]
    B, T = 4, 3
    x = images(B * T, 60, 80, seed=2)
    pos = np.arange(B) * 11
    out = A.fused(x, ops, pos, frames=T)
    ref = A.reference(x, ops, pos, frames=T)
    # Normalised: rounding / std.
    assert (out - ref).abs().max().item() < 2e-4
    stage = A.Augment(ops, ("video",))
    got = stage({"video": x.reshape(B, T, 3, 60, 80), "draw": pos})["video"]
    assert torch.equal(got.reshape(B * T, *got.shape[2:]), out)


def test_a_clip_s_frames_are_cropped_and_transformed_alike():
    # Identical frames stay identical: each clip draws once.
    ops = [
        fb.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((40, 56)),
        fb.HFlip(0.5),
        fb.RandomAffine(degrees=20, translate=(0.1, 0.1)),
        fb.ColorJitter(0.4, 0.4, 0.4, 0.1),
    ]
    B, T = 6, 4
    one = images(B, 60, 80, seed=7)
    clips = one[:, None].expand(B, T, 3, 60, 80).contiguous()
    out = A.Augment(ops, ("video",))({"video": clips, "draw": np.arange(B) * 13})["video"]
    assert all(torch.equal(out[b, t], out[b, 0]) for b in range(B) for t in range(T))
    # (and the draws differ between clips: the same frame in two clips is transformed differently)
    same = one[:1].expand(2, 3, 60, 80)[:, None].expand(2, T, 3, 60, 80).contiguous()
    two = A.Augment(ops, ("video",))({"video": same, "draw": np.array([1, 2])})["video"]
    assert not torch.equal(two[0, 0], two[1, 0])


def test_order_checked():
    with pytest.raises(ValueError):
        A.params([fb.Normalize(), fb.ColorJitter(0.1)], np.arange(2), 8, 8)


def test_one_channel_clips():
    ops = [fb.ColorJitter(0.5, 0.5), fb.Grayscale(), fb.Normalize((0.5,), (0.25,))]
    B, T = 4, 3
    x = images(B * T, 60, 80, seed=2)
    out = A.fused(x.reshape(B, T, 3, 60, 80), ops, np.arange(B))
    assert out.shape == (B, T, 1, 60, 80)
    ref = A.reference(x, ops, np.arange(B), frames=T)
    assert (out.reshape(ref.shape) - ref).abs().max().item() < 2e-4


def test_asymmetric_jitter_and_occlude():
    ops = [
        fb.ColorJitter(0.4, 0.4, 0.4, 0.1, asymmetric=0.3),
        fb.Occlude(p=1.0, count=(1, 2), size=(10, 20)),
    ]
    pos = np.arange(4000)
    p0, p1 = A.params(ops, pos, 64, 96, 0), A.params(ops, pos, 64, 96, 1)
    differ = (p0["cj_factors"] != p1["cj_factors"]).any(1)
    assert abs(differ.mean() - 0.3) < 0.03
    # Boxes are per sample, columns choose to use them.
    assert (p0["occlude"] == p1["occlude"]).all()
    x = images(8, 64, 96)
    pos = np.arange(8)
    out = A.fused(x, ops, pos, column=1)
    ref = A.reference(x, ops, pos, column=1)
    assert (out - ref).abs().max().item() < 1e-5
    b = p1["occlude"][0][0]
    y0, x0, h, w = (int(v) for v in b)
    reg = out[0, :, y0 : y0 + h, x0 : x0 + w]
    assert (reg == reg[:, :1, :1]).all()


def test_affine_fused_equals_reference():
    ops = [
        fb.RandomScale((1.0, 2**0.3), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((48, 64)),
        fb.HFlip(0.5),
        fb.RandomAffine(
            degrees=30, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=10, fill=(124, 116, 104)
        ),
        fb.ColorJitter(0.3, 0.3, 0.3, 0.05),
    ]
    x = images(8, 67, 91)
    pos = np.arange(8)
    out = A.fused(x, ops, pos)
    ref = A.reference(x, ops, pos)
    assert out.shape == (8, 3, 48, 64)
    # (bilinear weights in float32 vs float64 grids: a pixel at an exact fill boundary may differ)
    d = (out - ref).abs()
    assert (d > 1e-3).float().mean().item() < 2e-3 and d.mean().item() < 1e-4


def test_affine_alone_equals_torchvision():
    import torchvision.transforms.v2.functional as TF

    op = fb.RandomAffine(
        degrees=25, translate=(0.1, 0.05), scale=(0.9, 1.1), shear=(-8, 8, -4, 4), fill=(0, 0, 0)
    )
    x = images(6, 64, 80)
    pos = np.arange(6)
    g = fb.geometric.params([op], pos, 64, 80)
    out = A.reference(x, [op], pos)
    m = g["affine_inv"]
    for i in range(6):
        # Recover torchvision's parameters from the same draws.
        u = lambda k: fb.random.uniform(pos, 5, k)[i]  # noqa: E731
        angle = -25 + 50 * u(1)
        tx, ty = round((2 * u(2) - 1) * 0.1 * 80), round((2 * u(3) - 1) * 0.05 * 64)
        sc = 0.9 + 0.2 * u(4)
        shx, shy = -8 + 16 * u(5), -4 + 8 * u(6)
        tv = TF.affine(
            x[i : i + 1].float() / 255,
            angle=angle,
            translate=[tx, ty],
            scale=sc,
            shear=[shx, shy],
            interpolation=TF.InterpolationMode.BILINEAR,
            fill=0.0,
        )
        # Away from the fill boundary (torchvision blends it bilinearly, forebay switches).
        oy, ox = np.meshgrid(np.arange(64) + 0.5, np.arange(80) + 0.5, indexing="ij")
        qx = m[i, 0, 0] * ox + m[i, 0, 1] * oy + m[i, 0, 2]
        qy = m[i, 1, 0] * ox + m[i, 1, 1] * oy + m[i, 1, 2]
        inner = torch.as_tensor(
            (qx > 1.5) & (qx < 78.5) & (qy > 1.5) & (qy < 62.5), device=x.device
        )
        assert (out[i][:, inner] - tv[0][:, inner]).abs().max().item() < 1e-4


def test_affine_points_follow_the_image():
    """Points land where the image moved their pixels, through crop, flip and affine, for any keys.

    Each pixel stores its own source coordinates, read back at the mapped points."""
    import torch.nn.functional as F

    op = [
        fb.RandomScale((2**0.1, 2**0.3), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((60, 70)),
        fb.HFlip(1.0),
        fb.RandomAffine(degrees=40, scale=(0.9, 1.1)),
    ]
    H, W, N = 80, 100, 16
    yy, xx = torch.meshgrid(
        torch.arange(H, device="cuda") + 0.5, torch.arange(W, device="cuda") + 0.5, indexing="ij"
    )
    img = (
        torch.stack([20 + 2 * xx, 20 + 2.5 * yy, torch.zeros_like(xx)])
        .round()
        .to(torch.uint8)[None]
        .repeat(N, 1, 1, 1)
    )
    src = torch.tensor(
        np.random.default_rng(0).uniform([10, 10], [90, 70], (N, 8, 2)),
        dtype=torch.float32,
        device="cuda",
    )
    b = fb.geometric.apply(
        {"image": img, "pts": src.clone(), "draw": np.arange(N)},
        op,
        {"image": fb.Role.IMAGE, "pts": fb.Role.POINTS},
    )
    out, p = b["image"].float(), b["pts"]
    # grid_sample coordinates.
    g = torch.stack([p[..., 0] / 70 * 2 - 1, p[..., 1] / 60 * 2 - 1], -1)[:, :, None]
    v = F.grid_sample(out, g, mode="bilinear", align_corners=False)[..., 0]
    # (read only where every tap is image, not the affine's fill or the border)
    filled = F.grid_sample((out[:, :1] > 0).float(), g, mode="bilinear", align_corners=False)[
        :, 0, :, 0
    ]
    valid = (p[..., 0] > 1) & (p[..., 0] < 69) & (p[..., 1] > 1) & (p[..., 1] < 59) & (filled == 1)
    got = torch.stack([(v[:, 0] - 20) / 2, (v[:, 1] - 20) / 2.5], -1)
    assert valid.sum().item() >= 32
    # The field's uint8 step: 0.25 px.
    assert (got - src).abs().amax(-1)[valid].max().item() < 0.35


def test_randaugment_fused_equals_reference_and_pil():
    pytest.importorskip("PIL")
    from PIL import Image

    from forebay import randaugment as R

    x = images(32, 64, 80)
    x0 = x.clone()
    ra = fb.RandAugment(m=9, mstd=0.5, p=0.8, n=3)
    pos = np.arange(32)
    a = R.apply_reference(x, ra, pos)
    b = (A.fused(x, (ra,), pos) * 255).round()
    # The input is never written.
    assert (x == x0).all()
    assert ((a.int() - b.int()).abs() > 1).float().mean().item() < 1e-4
    # Each op against PIL itself (timm's op functions are thin wrappers over these).
    img = x[0].permute(1, 2, 0).cpu().numpy()
    pil = Image.fromarray(img)
    from PIL import ImageEnhance, ImageOps

    refs = {
        "Equalize": ImageOps.equalize(pil),
        "AutoContrast": ImageOps.autocontrast(pil),
        "SolarizeIncreasing": ImageOps.solarize(pil, 100),
        "ContrastIncreasing": ImageEnhance.Contrast(pil).enhance(1.6),
        "SharpnessIncreasing": ImageEnhance.Sharpness(pil).enhance(0.3),
        "ColorIncreasing": ImageEnhance.Color(pil).enhance(1.7),
        "Rotate": pil.rotate(17.0, resample=Image.BILINEAR, fillcolor=ra.fill),
    }
    args = {
        "SolarizeIncreasing": 100,
        "ContrastIncreasing": 1.6,
        "SharpnessIncreasing": 0.3,
        "ColorIncreasing": 1.7,
        "Rotate": 17.0,
    }
    for name, ref in refs.items():
        got = (
            R.pil_op(x[0], name, args.get(name, 0.0), ra.fill)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
            .astype(int)
        )
        assert np.abs(got - np.asarray(ref).astype(int)).max() <= 1, name
    # In the augment stage: RandAugment, then the float ops; fused == reference.
    ops = [ra, fb.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))]
    out, ref = A.fused(x, ops, pos), A.reference(x, ops, pos)
    assert ((out - ref).abs() > 1 / 255 / 0.25 + 1e-4).float().mean().item() < 1e-4


@pytest.mark.parametrize("mode", [fb.EraseMode.PIXEL, fb.EraseMode.RAND, fb.EraseMode.CONST])
def test_random_erasing_modes(mode):
    ops = [
        fb.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
        fb.RandomErasing(p=1.0, scale=(0.1, 1 / 3), ratio=(0.3, 1 / 0.3), mode=mode, value=0.7),
    ]
    x = images(16, 64, 80)
    pos = np.arange(16)
    out, ref = A.fused(x, ops, pos), A.reference(x, ops, pos)
    assert (out - ref).abs().max().item() < 1e-4
    pr = A.params(ops, pos, 64, 80)
    vals = []
    for s in range(16):
        i, j, h, w = (int(v) for v in pr["erase"][s])
        assert h > 0
        vals.append(out[s, :, i : i + h, j : j + w].reshape(3, -1))
    if mode is fb.EraseMode.PIXEL:
        v = torch.cat([z.reshape(-1) for z in vals])
        assert abs(v.mean().item()) < 0.02 and abs(v.std().item() - 1) < 0.02
    elif mode is fb.EraseMode.RAND:
        # One colour per box and channel.
        assert all((z == z[:, :1]).all() for z in vals)
    else:
        assert all((z == 0.7).all() for z in vals)


def test_flip_pairs_normal_affine_and_video_points():
    # Two points mirrored across the vertical axis: after a flip with pairs, index 0 is still the
    # image-left one.
    ops = [fb.HFlip(1.0, pairs=((0, 1),))]
    pts = torch.tensor([[[10.5, 20.0], [50.5, 20.0]]] * 3, device="cuda")
    img = torch.zeros(3, 3, 40, 61, dtype=torch.uint8, device="cuda")
    out = fb.geometric.apply(
        {"image": img, "pts": pts, "draw": np.arange(3)},
        ops,
        {"image": fb.Role.IMAGE, "pts": fb.Role.POINTS},
    )
    assert (out["pts"][:, 0, 0] < out["pts"][:, 1, 0]).all()
    # Normal draws: angle std = degrees, scale std = scale.
    op = fb.RandomAffine(degrees=18, scale=0.1, translate=(0.05, 0.05), dist=fb.Dist.NORMAL)
    g = fb.geometric.params([op], np.arange(20000), 64, 64)
    lin = np.linalg.inv(g["affine_inv"])[:, :2, :2]
    sc = np.sqrt(np.abs(np.linalg.det(lin)))
    ang = np.degrees(np.arctan2(lin[:, 1, 0], lin[:, 0, 0]))
    assert abs(sc.mean() - 1) < 0.005 and abs(sc.std() - 0.1) < 0.005
    assert abs(ang.std() - 18) < 0.5
    # Video clips [B, T, 3, H, W] with points [B, T, N, 2] through augment: one draw per clip.
    v = torch.randint(0, 255, (2, 4, 3, 32, 48), dtype=torch.uint8, device="cuda")
    p = torch.rand(2, 4, 5, 2, device="cuda") * 30
    st = A.Augment(
        [fb.HFlip(1.0), fb.RandomAffine(degrees=10)], ("video",), targets={"pts": fb.Role.POINTS}
    )
    b = st({"video": v, "pts": p, "draw": np.arange(2)})
    assert b["video"].shape == (2, 4, 3, 32, 48) and b["pts"].shape == (2, 4, 5, 2)
    f = fb.geometric.params([fb.HFlip(1.0), fb.RandomAffine(degrees=10)], np.arange(2), 32, 48)[
        "fwd"
    ]
    q = (
        torch.einsum(
            "bij,btnj->btni", torch.as_tensor(f[:, :2, :2], device="cuda", dtype=torch.float32), p
        )
        + torch.as_tensor(f[:, :2, 2], device="cuda", dtype=torch.float32)[:, None, None]
    )
    assert torch.allclose(b["pts"], q, atol=1e-3)


def test_intrinsics_follow_the_image():
    # 3D points projected with K land where the transformed image puts them, for K' after the
    # geometric ops and after a lane-style crop + resize.
    K = torch.tensor([[[300.0, 0, 40.0], [0, 300.0, 30.0], [0, 0, 1]]] * 3, device="cuda")
    X = torch.tensor([[0.1, -0.05, 2.0], [-0.2, 0.1, 3.0], [0.0, 0.0, 1.5]], device="cuda")

    def proj(Km):
        u = torch.einsum("bij,nj->bni", Km, X)
        return u[..., :2] / u[..., 2:]

    # OpenCV pixel coordinates.
    pts_cv = proj(K)
    ops = [
        fb.RandomScale((1.0, 2**0.3), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((48, 64)),
        fb.HFlip(0.5),
        fb.RandomAffine(degrees=20, scale=(0.9, 1.1)),
    ]
    img = torch.zeros(3, 3, 60, 80, dtype=torch.uint8, device="cuda")
    b = fb.geometric.apply(
        {"image": img, "K": K, "pts": pts_cv + 0.5, "draw": np.arange(3)},
        ops,
        {"image": fb.Role.IMAGE, "K": fb.Role.INTRINSICS, "pts": fb.Role.POINTS},
    )
    # Points are in continuous coordinates.
    assert torch.allclose(proj(b["K"]) + 0.5, b["pts"], atol=1e-3)
    crop = torch.tensor([[10.0, 5.0, 40.0, 30.0]] * 3)
    K2 = fb.geometric.crop_intrinsics(K.cpu(), crop, (60, 80))
    expect = (pts_cv.cpu() + 0.5 - crop[:, None, :2]) * torch.tensor([80 / 40.0, 60 / 30.0]) - 0.5
    assert torch.allclose(proj(K2.cuda().float()).cpu(), expect.float(), atol=1e-3)


@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
@pytest.mark.parametrize(
    "ops",
    [
        (fb.Normalize(),),
        (fb.HFlip(), fb.ColorJitter(0.4, 0.4, 0.4, 0.1), fb.Normalize()),
        (fb.RandomAffine(degrees=20.0), fb.GaussianBlur(5), fb.RandomErasing(p=1.0)),
    ],
    ids=["normalize", "contrast", "blur"],
)
def test_float_images_match_their_bytes(ops, dtype):
    x = torch.randint(0, 256, (6, 3, 40, 32), dtype=torch.uint8, device="cuda")
    # (divided on the host: the GPU's float division may differ in the last bit)
    y = (x.cpu().float() / 255).to("cuda")
    draws = np.arange(6)
    a, b = A.fused(x, ops, draws, dtype=dtype), A.fused(y, ops, draws, dtype=dtype)
    torch.testing.assert_close(a, b, rtol=0, atol=2e-2 if dtype else 1e-5)


def test_randaugment_refuses_float_images():
    x = torch.zeros(2, 3, 32, 32, device="cuda")
    with pytest.raises(Exception, match="RandAugment works on uint8 images, got float32"):
        A.fused(x, (fb.RandAugment(),), [0, 1])
