"""forebay's built-in stages on the CPU (forebay_augment, through forebay._forebay.Cpu*Exec): host
batches (NumPy, CPU PyTorch) give what the torch references give, with the same draws. With
FOREBAY_GPU_TESTS=1 they are also compared with the GPU stages: bit-identical where the GPU path is
integer or uint8-rounded (the geometric warp of images and masks, points, RandAugment, Mixup,
Mosaic), float rounding elsewhere (the GPU's division and transcendentals are not IEEE-exact)."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from _pixel_edges import on_pixel_edge  # noqa: E402

import forebay as fb  # noqa: E402
import forebay.augment as A  # noqa: E402
import forebay.geometric as G  # noqa: E402
from forebay import _forebay  # noqa: E402
from forebay.randaugment import NAMES  # noqa: E402

pytestmark = pytest.mark.skipif(
    not hasattr(_forebay, "CpuAugmentExec"), reason="needs forebay's CPU stages"
)
gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="needs FOREBAY_GPU_TESTS=1 and a GPU (compares with the GPU stages)",
)


def images(n=12, h=67, w=91, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 256, (n, 3, h, w), generator=g, dtype=torch.uint8)
    # Flat-ish regions: equal channels (hue's maxc == minc branch).
    x[: n // 3] = x[: n // 3] // 4 * 4
    x[0, :, :10] = 128
    return x


_AFFINE = fb.RandomAffine(
    degrees=30, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=10, fill=(124, 116, 104)
)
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
    "gamma_ranges_blur": [
        fb.RandomGamma(((0.25, 1.0), (1.0, 4.0)), p=0.9),
        fb.GaussianBlur(5, sigma=(0.5, 1.5), p=0.7),
        fb.Normalize(),
    ],
    "blur": [fb.GaussianBlur(9, sigma=(0.1, 2.0), p=0.6)],
    "box_blur": [fb.BoxBlur((0, 12.8), p=0.8)],
    "noise_uniform": [fb.RandomNoise((0, 0.5), p=0.9)],
    "noise_normal": [fb.RandomNoise((0, 0.2), p=0.9, dist=fb.Dist.NORMAL)],
    "solarize": [fb.RandomSolarize(128, p=0.6)],
    "solarize_every_value": [fb.RandomSolarize(0, p=0.6)],
    "solarize_blur": [
        fb.GaussianBlur(9, sigma=(0.1, 2.0), p=0.5),
        fb.RandomSolarize(100, p=0.6),
        fb.RandomNoise((0, 0.2), p=0.5, dist=fb.Dist.NORMAL),
        fb.Normalize(),
    ],
    "normalize": [fb.Normalize()],
    "erasing": [fb.RandomErasing(0.9, value=(0.1, 0.2, 0.3))],
    "erasing_pixel": [fb.Normalize(), fb.RandomErasing(0.9, mode=fb.EraseMode.PIXEL)],
    "erasing_rand_bgr": [fb.Normalize(bgr=True), fb.RandomErasing(0.9, mode=fb.EraseMode.RAND)],
    "occlude_mean": [
        fb.ColorJitter(0.4, 0.4, 0.4, 0.1),
        fb.Occlude(p=1.0, count=(1, 2), size=(10, 20)),
    ],
    "occlude_fill": [
        fb.Normalize(),
        fb.Occlude(p=1.0, count=(1, 3), size=(0.1, 0.4), relative=True, centered=True, fill=0),
    ],
    "geometric": [
        fb.RandomScale((2**-0.2, 2**0.4), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((48, 64)),
        fb.HFlip(0.5),
        fb.VFlip(0.3),
    ],
    "affine": [
        fb.RandomScale((1.0, 2**0.3), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((48, 64)),
        fb.HFlip(0.5),
        _AFFINE,
        fb.ColorJitter(0.3, 0.3, 0.3, 0.05),
    ],
    "randaugment": [
        fb.RandAugment(n=2, m=9, mstd=0.5),
        fb.ColorJitter(0.2, 0.2, 0.2),
        fb.Normalize(),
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


def _tol(name):
    # The GPU stage's tolerances against torchvision (test_augment): float rounding only.
    return (
        2e-4
        if name in ("simclr", "all_no_blur", "one_channel_chain", "one_channel_blur")
        else 5e-5
        if name in ("geometric", "affine")
        else 5e-6
    )


@pytest.mark.parametrize("name", list(CASES))
def test_augment_matches_reference(name):
    ops = CASES[name]
    x = images()
    pos = np.arange(100, 100 + len(x))
    ref = A.reference(x, ops, pos)
    out = A.fused(x.numpy(), ops, pos)
    assert isinstance(out, np.ndarray) and out.dtype == np.float32 and out.shape == tuple(ref.shape)
    err = np.abs(out - ref.numpy()).max()
    assert err < _tol(name), f"{name}: max |cpu - torchvision| = {err}"


@gpu
@pytest.mark.parametrize("name", list(CASES))
def test_augment_equals_gpu(name):
    ops = CASES[name]
    x = images()
    pos = np.arange(100, 100 + len(x))
    out = A.fused(x, ops, pos)
    assert isinstance(out, torch.Tensor) and out.device.type == "cpu"
    want = A.fused(x.cuda(), ops, pos).cpu()
    assert (out - want).abs().max().item() < _tol(name), name


def test_noise_draws_are_the_kernels():
    """The per-pixel hash (RandomNoise's 256 levels: integer and exact) equals the kernel's
    reference bit for bit; RandomErasing's per-pixel N(0, 1) equals it to float rounding (log /
    cos)."""
    x = images(6, 40, 52)
    pos = np.arange(6) * 13 + 5
    # Alpha 1: the output is the noise.
    ops = [fb.RandomNoise((1.0, 1.0), p=1.0)]
    out = torch.from_numpy(A.fused(x.numpy(), ops, pos))
    keys = A.params(ops, pos, 40, 52)["noise_key"]
    P = 40 * 52
    for i in range(6):
        for c in range(3):
            want = A._uniform_noise_ref(int(keys[i]), torch.arange(P) + c * P).view(40, 52)
            assert torch.equal(out[i, c], want), (i, c)
    ops = [fb.RandomErasing(1.0, scale=(0.2, 0.3), mode=fb.EraseMode.PIXEL)]
    out = torch.from_numpy(A.fused(x.numpy(), ops, pos))
    pr = A.params(ops, pos, 40, 52)
    for i in range(6):
        y0, x0, h, w = (int(v) for v in pr["erase"][i])
        assert h > 0
        yy, xx = torch.meshgrid(torch.arange(y0, y0 + h), torch.arange(x0, x0 + w), indexing="ij")
        for c in range(3):
            want = A._noise_ref(int(pr["erase_key"][i]), c * P + yy * 52 + xx)
            assert (out[i, c, y0 : y0 + h, x0 : x0 + w] - want).abs().max().item() < 1e-6


def test_augment_dtypes_clips_strides_and_threads():
    ops = CASES["simclr"]
    x = images(8, 60, 80, seed=1)
    pos = np.arange(8)
    a = A.fused(x, ops, pos)
    for dt in (torch.bfloat16, torch.float16):
        h = A.fused(x, ops, pos, dtype=dt)
        # The float32 values, rounded to nearest even.
        assert h.dtype == dt and torch.equal(h, a.to(dt))
    # Strided (channels-last) clips [B, T, 3, H, W], one draw per clip, equal the contiguous form.
    clip = x.reshape(4, 2, 3, 60, 80).permute(0, 1, 3, 4, 2).contiguous().permute(0, 1, 4, 2, 3)
    flat = A.fused(x, ops, pos[:4], 2)
    got = A.fused(clip, ops, pos[:4])
    assert got.shape == (4, 2, *flat.shape[1:]) and torch.equal(got.reshape(flat.shape), flat)
    # Any thread count: the same batch.
    from forebay.geometric import _native_geo

    gops = [o for o in ops if isinstance(o, A._GEOMETRIC)]
    outs = []
    ex = _forebay.CpuAugmentExec(_native_geo(gops), A._native_aug(ops))
    for t in (1, 3):
        pool = _forebay.CpuPool(t)
        assert pool.threads == t
        outs.append(np.asarray(ex.run(x.numpy(), 1, pos.tolist(), 0, True, pool=pool)))
    assert np.array_equal(outs[0], outs[1]) and np.array_equal(outs[0], a.numpy())
    # Inside using_stage_pool, the stages run on that pool.
    from forebay.host import stage_pool, using_stage_pool

    p2 = _forebay.CpuPool(2)
    assert stage_pool() is not p2
    with using_stage_pool(p2):
        assert stage_pool() is p2
        assert torch.equal(A.fused(x, ops, pos), a)
    assert stage_pool() is not p2


_LUT_OPS = (
    "AutoContrast",
    "Equalize",
    "Invert",
    "PosterizeIncreasing",
    "SolarizeIncreasing",
    "SolarizeAdd",
)


def _ra_images(n=24):
    g = torch.Generator().manual_seed(3)
    x = torch.randint(0, 256, (n, 3, 40, 52), dtype=torch.uint8, generator=g)
    # Flat.
    x[8:12] = x[8:12, :, :1, :1]
    # Four values per channel.
    x[12:16] = x[12:16] // 64 * 64
    return x


@pytest.mark.parametrize("name", sorted(NAMES))
def test_randaugment_ops_match_reference(name):
    """Each RandAugment op == PIL's arithmetic in torch (apply_reference), magnitudes 0 .. 10: LUT
    ops exactly, the others to one level (as the GPU stage)."""
    from forebay.randaugment import RandAugment, apply_reference

    x = _ra_images()
    ra = RandAugment(ops=(name,), n=1, m=10.0, mstd=float("inf"), p=1.0)
    pos = np.arange(len(x)) * 11 + 7
    want = apply_reference(x, ra, pos).int()
    got = (A.fused(x, (ra,), pos) * 255).round().int()
    d = (want - got).abs()
    assert d.max().item() <= (0 if name in _LUT_OPS else 1), name
    # (float32 coordinates: rarely the other side of PIL's floor)
    assert (d > 0).float().mean().item() < 0.01, name


@gpu
def test_randaugment_equals_gpu():
    """Bit-identical."""
    from forebay.randaugment import RandAugment

    x = _ra_images(48)
    for ra in [
        RandAugment(ops=(n,), n=1, m=10.0, mstd=sd, p=1.0)
        for n in NAMES
        for sd in (float("inf"), 0.0)
    ] + [RandAugment(m=9, n=3, mstd=0.5, p=0.9)]:
        for seed in range(3):
            pos = np.arange(len(x)) * 11 + 1000 * seed
            got = (A.fused(x, (ra,), pos) * 255).round().int()
            want = (A.fused(x.cuda(), (ra,), pos) * 255).round().int().cpu()
            assert torch.equal(got, want), (ra.ops, seed)


GEO_OPS = [
    (
        G.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        G.RandomCrop((200, 300)),
        G.HFlip(0.5, pairs=((0, 1), (2, 4))),
        G.VFlip(0.3),
    ),
    (
        G.RandomAffine(
            degrees=20,
            translate=(0.1, 0.1),
            scale=(0.8, 1.2),
            shear=(-5, 5, -3, 3),
            p=0.8,
            fill=(124, 116, 104),
        ),
        G.HFlip(0.5),
    ),
    (
        G.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        G.RandomCrop((180, 260)),
        G.RandomAffine(degrees=10, dist=fb.Dist.NORMAL, translate=(0.05, 0.05), scale=0.1),
    ),
]
ROLES = {
    "img": fb.Role.IMAGE,
    "flow": fb.Role.VECTOR_FIELD,
    "mask": fb.Role.MASK,
    "valid": fb.Role.MASK,
    "depth": fb.Role.DEPTH,
    "clip": fb.Role.IMAGE,
    "pts": fb.Role.POINTS,
    "lmk": fb.Role.POINTS_INDEX,
    "boxes": fb.Role.BOXES,
    "K": fb.Role.INTRINSICS,
}


def _geo_batch(layout, B=6, H=240, W=320, seed=0):
    g = torch.Generator().manual_seed(seed)
    img = torch.randint(0, 256, (B, 3, H, W), dtype=torch.uint8, generator=g)
    if layout == "nhwc":
        img = img.permute(0, 2, 3, 1).contiguous()
    boxes = torch.rand((B, 4, 5), generator=g) * 100
    boxes[..., 2:4] += boxes[..., 0:2]
    return {
        "img": img,
        "flow": torch.randn((B, H, W, 3), generator=g) * 10,
        "mask": torch.randint(0, 5, (B, H, W), dtype=torch.int64, generator=g),
        "valid": torch.rand((B, H, W), generator=g) > 0.5,
        "depth": torch.rand((B, 1, H, W), generator=g).half(),
        "clip": torch.rand((B, 2, 3, H, W), generator=g),
        "pts": torch.rand((B, 6, 3), generator=g) * torch.tensor([W, H, 1.0]),
        "lmk": torch.rand((B, 6, 2), generator=g) * torch.tensor([W, H]),
        "boxes": boxes,
        "K": torch.tensor([[300.0, 0, W / 2], [0, 310.0, H / 2], [0, 0, 1]]).repeat(B, 1, 1),
        "draw": np.arange(B) * 7 + 3,
    }


@pytest.mark.parametrize("ops", GEO_OPS)
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
def test_geometric_matches_reference(ops, layout):
    """Every role through forebay._forebay.CpuGeometricExec == apply_reference (torch), the GPU
    stage's tolerances."""
    batch = _geo_batch(layout)
    want = G.apply_reference(dict(batch), ops, ROLES)
    got = G.apply(dict(batch), ops, ROLES)
    for c in ROLES:
        a, b = want[c], got[c]
        assert isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype, c
        d = (a.float() - b.float()).abs()
        if c == "img":
            assert d.max() <= 1 and d.mean() < 1e-3, (c, d.max().item(), d.mean().item())
        elif c in ("mask", "valid"):
            # Nearest: only a point on the edge between two pixels can take either of them.
            assert on_pixel_edge(ops, batch["draw"], *batch["mask"].shape[1:])[
                (d > 0).cpu()
            ].all(), c
        else:
            assert d.max() < 2e-3 * max(1.0, a.float().abs().max().item()), (c, d.max().item())
    np_out = G.apply(
        {"img": batch["img"].numpy(), "draw": batch["draw"]}, ops, {"img": ROLES["img"]}
    )
    assert isinstance(np_out["img"], np.ndarray) and np.array_equal(
        np_out["img"], got["img"].numpy()
    )


@gpu
@pytest.mark.parametrize("ops", GEO_OPS)
def test_geometric_equals_gpu(ops):
    """uint8 images (bilinear, rounded), masks (nearest), points, boxes and intrinsics equal the
    GPU's bit for bit; float targets to rounding (the GPU's FMA contraction of the vector field's
    linear map differs per lane)."""
    batch = _geo_batch("nchw", B=16, seed=1)
    got = G.apply(dict(batch), ops, ROLES)
    want = G.apply(
        {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}, ops, ROLES
    )
    for c in ROLES:
        a, b = got[c], want[c].cpu()
        if c in ("img", "mask", "valid", "pts", "lmk", "boxes", "K", "depth", "clip"):
            assert torch.equal(a, b), c
        else:
            assert (a - b).abs().max().item() < 1e-6 * max(1.0, b.abs().max().item()), c


@pytest.mark.parametrize("mode", list(fb.MixupMode))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("clip", [False, True])
def test_mixup_matches_reference(mode, dtype, clip):
    from forebay.mixup import Mixup, apply, apply_reference

    g = torch.Generator().manual_seed(2)
    x = torch.rand((8, 4, 3, 64, 80) if clip else (8, 3, 64, 80), generator=g).to(dtype)
    labels = np.arange(8) % 5
    # Draws cover mixup, cutmix and no-op samples.
    for seed in range(6):
        mx = Mixup(mode=mode, num_classes=5, switch_prob=0.5, label_smoothing=0.1)
        a, ta = apply_reference(x, labels, mx, np.arange(8) + 100 * seed)
        b, tb = apply(x, labels, mx, np.arange(8) + 100 * seed)
        assert a.shape == b.shape and a.dtype == b.dtype and tb.dtype == torch.float32
        tol = 1e-6 if dtype == torch.float32 else 1e-2
        assert (a.float() - b.float()).abs().max() <= tol, (mode, seed)
        assert torch.allclose(ta, tb, atol=1e-6)
        if os.environ.get("FOREBAY_GPU_TESTS") == "1" and torch.cuda.is_available():
            q, tq = apply(x.cuda(), labels, mx, np.arange(8) + 100 * seed)
            assert torch.equal(q.cpu(), b) and torch.equal(tq.cpu(), tb)
    xn = np.random.default_rng(0).random((8, 3, 16, 16), dtype=np.float32)
    b, t = apply(xn, labels, Mixup(num_classes=5), np.arange(8))
    assert isinstance(b, np.ndarray) and isinstance(t, np.ndarray) and t.shape == (8, 5)


def _mosaic_batch(S, n=8, seed=0):
    rng = np.random.default_rng(seed)
    sizes = [(int(rng.integers(S // 2, S + 1)), int(rng.integers(S // 2, S + 1))) for _ in range(n)]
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
    return images, sizes, boxes, cls


@pytest.mark.parametrize("hsv", [True, False])
def test_mosaic_matches_reference(hsv):
    from forebay import mosaic as MO

    S = 96
    m = MO.Mosaic(imgsz=S) if hsv else MO.Mosaic(imgsz=S, hsv=None, fliplr=0.0)
    for seed in range(3):
        images, sizes, boxes, cls = _mosaic_batch(S, seed=seed)
        pos = np.arange(8) * 5 + seed
        img, bx, cl = MO.apply(images, sizes, boxes, cls, m, pos)
        rimg, rbx, rcl = MO.apply_reference(
            images, sizes, boxes, cls, m, pos, draws=MO.params(m, pos)
        )
        d = (img.int() - rimg.int()).abs()
        assert (d > 1).float().mean().item() < 1e-3 and d.max().item() <= (8 if hsv else 1), seed
        for p, q in zip(cl, rcl):
            assert torch.equal(p, q)
        for p, q in zip(bx, rbx):
            assert torch.allclose(p, q, atol=1e-3)
        if os.environ.get("FOREBAY_GPU_TESTS") == "1" and torch.cuda.is_available():
            gimg, gbx, _ = MO.apply(images.cuda(), sizes, boxes, cls, m, pos)
            # (the GPU's float32 composition rounds a rare boundary value the other way, as above)
            gd = (gimg.cpu().int() - img.int()).abs()
            assert (gd > 0).float().mean().item() < 1e-4 and gd.max().item() <= (
                16 if hsv else 1
            ), seed
            assert all(torch.equal(p, q.cpu()) for p, q in zip(bx, gbx))


@pytest.mark.parametrize(
    ("hm", "coords"),
    [
        (fb.Heatmaps(sigma=1.5, stride=4), fb.Coords.INDEX),
        (
            fb.Heatmaps(
                sigma=2.0, stride=2, along=1.0, contours=((False, (0, 1, 2, 3)), (True, (4, 5, 6)))
            ),
            fb.Coords.INDEX,
        ),
        (fb.Heatmaps(sigma=1.5, stride=4, snap=True), fb.Coords.CONTINUOUS),
    ],
)
def test_heatmaps_match_reference(hm, coords):
    from forebay.heatmap import apply, apply_reference

    pts = torch.rand(2, 8, 7, 2, generator=torch.Generator().manual_seed(1)) * torch.tensor(
        [255.0, 191.0]
    )
    got = apply(pts, hm, 192, 256, coords)
    want = apply_reference(pts, hm, 192, 256, coords)
    assert got.shape == want.shape == (2, 8, 7, 192 // hm.stride, 256 // hm.stride)
    # float32 rounding of the covariance terms.
    tol = 2e-4 if hm.along else 1e-6
    assert (got - want).abs().max().item() < tol
    assert np.array_equal(apply(pts.numpy(), hm, 192, 256, coords), got.numpy())
    if os.environ.get("FOREBAY_GPU_TESTS") == "1" and torch.cuda.is_available():
        assert (apply(pts.cuda(), hm, 192, 256, coords).cpu() - got).abs().max().item() < tol


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    from PIL import Image

    tmp = tmp_path_factory.mktemp("cpu_stages")
    rng = np.random.default_rng(0)
    for c in ("a", "b"):
        d = tmp / "img" / c
        d.mkdir(parents=True)
        for i in range(16):
            h, w = (int(v) for v in rng.integers(80, 200, 2))
            y, x = np.mgrid[0:h, 0:w]
            a = np.stack([(x * 255 // w), (y * 255 // h), ((x * y + 37 * i) % 256)], -1).astype(
                np.uint8
            )
            Image.fromarray(a).save(d / f"{i:03d}.jpg", quality=90)
    out = str(tmp / "ds")
    os.makedirs(out)
    fb.index.files(out, str(tmp / "img" / "**" / "*.jpg"), fields_from_path=fb.index.PARENT)
    return out


_PIPE_OPS = [
    fb.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
    fb.RandomCrop((40, 40)),
    fb.HFlip(0.5),
    fb.ColorJitter(0.4, 0.4, 0.4, 0.1),
    fb.Normalize(),
]


def _first(p):
    it = p.steps()
    _, b = next(it)
    it.close()
    return b


def test_cpu_pipeline_runs_the_stages(root):
    """A CPU pipeline (no to_*(): NumPy) runs augment / geometric / mixup natively; the batch equals
    the reference ops applied to the plain uint8 batch."""
    base = fb.Pipeline(
        fb.Plan(fb.Dataset(root), global_batch_size=8, seed=3), fb.Image(), fb.Fields("label")
    ).transform(fb.RandomResizedCrop(48), fb.HFlip())
    x = _first(base)
    b = _first(base.transform(*_PIPE_OPS))
    assert (
        isinstance(b["image"], np.ndarray)
        and b["image"].dtype == np.float32
        and b["image"].shape == (8, 3, 40, 40)
    )
    ref = A.reference(torch.from_numpy(x["image"]), _PIPE_OPS, x["draw"])
    assert np.abs(b["image"] - ref.numpy()).max() < 2e-4
    g = _first(base.transform(fb.RandomAffine(degrees=10)))
    assert g["image"].dtype == np.uint8 and g["image"].shape == (8, 3, 48, 48)
    t = _first(base.transform(fb.Normalize()).mixup(fb.Mixup(num_classes=2)).to_torch("cpu"))
    assert (
        t["image"].dtype == torch.float32
        and t["target"].shape == (8, 2)
        and t["target"].dtype == torch.float32
    )


@gpu
def test_cpu_pipeline_equals_gpu_pipeline(root):
    """The same pipeline on the CPU and on the GPU (resize=CPU: identical uint8 batches) gives the
    same augmented batches, to float rounding."""
    p = fb.Pipeline(
        fb.Plan(fb.Dataset(root), global_batch_size=8, seed=3), fb.Image(resize_on=fb.On.CPU)
    ).transform(fb.RandomResizedCrop(48), fb.HFlip(), *_PIPE_OPS)
    a = _first(p)["image"]
    b = _first(p.to_torch("cuda:0"))["image"].cpu().numpy()
    assert np.abs(a - b).max() < 1e-5


def test_cpu_stages_need_neither_torch_nor_cuda(root):
    code = f"""
        import sys
        import numpy as np
        import forebay as fb
        p = (fb.Pipeline(fb.Plan(fb.Dataset({root!r}), global_batch_size=8, seed=3), fb.Image())
             .transform(fb.RandomResizedCrop(48), fb.HFlip(), fb.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8), fb.RandomCrop((40, 40)), fb.HFlip(0.5), fb.ColorJitter(0.4, 0.4, 0.4, 0.1), fb.Normalize()))
        it = p.steps()
        _, b = next(it)
        it.close()
        assert isinstance(b["image"], np.ndarray) and b["image"].dtype == np.float32, type(b["image"])
        assert "torch" not in sys.modules
        assert "libcuda" not in (open("/proc/self/maps").read() if sys.platform == "linux" else "")
        print("ok")
    """  # noqa: E501
    r = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


def test_cpu_stages_read_host_tensors_in_place():
    from forebay import _forebay as F

    pool = F.CpuPool(1)
    ex = F.CpuHeatmapExec([(-1, -1), (-1, -1)], (8, 8), (8, 8), 1.0, 3.0, 0.0, False, 0.5)
    hm = ex.run(np.full((1, 2, 2), 3.0, np.float32), pool=pool)
    # A forebay HostTensor as a stage's input.
    pts = hm.reinterpret("float32", [1, 64, 2])
    ex2 = F.CpuHeatmapExec([(-1, -1)] * 64, (8, 8), (8, 8), 1.0, 3.0, 0.0, False, 0.5)
    ex2.run(pts, pool=pool)
    # Still in the batch.
    assert np.asarray(pts).shape == (1, 64, 2)
    # A wrong-sized destination leaves the tensor in the batch too.
    with pytest.raises(ValueError, match="copy_to_host"):
        pts.copy_to_host(np.empty(3, np.uint8))
    assert np.asarray(pts).shape == (1, 64, 2)


def test_text_take_checks_the_valid_flags():
    from forebay import _forebay as F

    t = F.TextOps([])
    offs, data = np.array([0, 1, 2, 3], np.int64), np.frombuffer(b"abc", np.uint8).copy()
    with pytest.raises(ValueError, match="valid flags"):
        t.take(offs, data, np.ones(1, np.uint8), np.array([2], np.int64), np.array([0], np.int64))


FLOAT_CHAINS = [
    (fb.Normalize(),),
    (fb.HFlip(), fb.Normalize()),
    (
        fb.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        fb.RandomCrop((24, 28)),
        fb.HFlip(),
    ),
    (fb.RandomAffine(degrees=20.0), fb.ColorJitter(0.4, 0.4, 0.4, 0.1), fb.GaussianBlur(5)),
    (fb.ColorJitter(0.4, 0.4, 0.4), fb.RandomGrayscale(0.5), fb.RandomErasing(p=1.0)),
]


@pytest.mark.parametrize(
    "ops", FLOAT_CHAINS, ids=lambda ops: "-".join(type(o).__name__ for o in ops)
)
@pytest.mark.parametrize("video", [False, True])
def test_augment_reads_float_images_as_it_reads_their_bytes(ops, video):
    from forebay.augment import fused

    rng = np.random.default_rng(0)
    shape = (6, 2, 3, 40, 64) if video else (6, 3, 40, 64)
    x = rng.integers(0, 256, shape, np.uint8)
    y = x.astype(np.float32) / np.float32(255)
    draws = np.arange(6)
    np.testing.assert_array_equal(fused(y, ops, draws), fused(x, ops, draws))
    # (any strides: here every second column)
    np.testing.assert_array_equal(
        fused(y[..., ::2], ops, draws), fused(np.ascontiguousarray(y[..., ::2]), ops, draws)
    )


def test_augment_refuses_other_input():
    from forebay.augment import fused

    x = np.zeros((2, 3, 32, 32), np.float32)
    with pytest.raises(ValueError, match="RandAugment works on uint8 images, got float32"):
        fused(x, (fb.RandAugment(),), [0, 1])
    with pytest.raises(ValueError, match=r"uint8 images, or float32 images in \[0, 1\]"):
        fused(x.astype(np.float64), (fb.Normalize(),), [0, 1])
