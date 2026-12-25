"""The Rust executors and fused kernels equal the reference paths (torch; slice-filled boxes)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from _pixel_edges import on_pixel_edge  # noqa: E402

import forebay as fb  # noqa: E402
import forebay.augment as A  # noqa: E402
import forebay.geometric as G  # noqa: E402

OPS = [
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


@pytest.mark.parametrize("ops", OPS)
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
def test_geometric_exec_equals_reference(ops, layout):
    """forebay._forebay.GeometricExec (every role, from Rust) == apply_reference (torch)."""
    g = torch.Generator(device="cuda").manual_seed(0)
    B, H, W = 5, 240, 320
    img = torch.randint(0, 256, (B, 3, H, W), device="cuda", dtype=torch.uint8, generator=g)
    # u, v and a validity-like channel.
    flow = torch.randn((B, H, W, 3), device="cuda", generator=g) * 10
    mask = torch.randint(0, 5, (B, H, W), device="cuda", dtype=torch.int64, generator=g)
    valid = torch.rand((B, H, W), device="cuda", generator=g) > 0.5
    depth = torch.rand((B, 1, H, W), device="cuda", generator=g).half()
    clip = torch.rand((B, 2, 3, H, W), device="cuda", generator=g)
    pts = torch.rand((B, 6, 3), device="cuda", generator=g) * torch.tensor(
        [W, H, 1.0], device="cuda"
    )
    boxes = torch.rand((B, 4, 5), device="cuda", generator=g) * 100
    boxes[..., 2:4] += boxes[..., 0:2]
    K = torch.tensor([[300.0, 0, W / 2], [0, 310.0, H / 2], [0, 0, 1]], device="cuda").repeat(
        B, 1, 1
    )
    if layout == "nhwc":
        img = img.permute(0, 2, 3, 1).contiguous()
    batch = {
        "img": img,
        "flow": flow,
        "mask": mask,
        "valid": valid,
        "depth": depth,
        "clip": clip,
        "pts": pts,
        "boxes": boxes,
        "K": K,
        "draw": np.arange(B) * 7 + 3,
    }
    roles = {
        "img": fb.Role.IMAGE,
        "flow": fb.Role.VECTOR_FIELD,
        "mask": fb.Role.MASK,
        "valid": fb.Role.MASK,
        "depth": fb.Role.DEPTH,
        "clip": fb.Role.IMAGE,
        "pts": fb.Role.POINTS,
        "boxes": fb.Role.BOXES,
        "K": fb.Role.INTRINSICS,
    }
    want = G.apply_reference(dict(batch), ops, roles)
    got = G.apply(dict(batch), ops, roles)
    for c in roles:
        a, b = want[c], got[c]
        assert a.shape == b.shape and a.dtype == b.dtype, c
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


@pytest.mark.parametrize("mode", list(fb.MixupMode))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("clip", [False, True])
def test_rust_mixup_equals_reference(mode, dtype, clip):
    """forebay.mixup.apply (draws in Rust, the mix and targets kernels through forebay.kernel) ==
    apply_reference (torch)."""
    from forebay.mixup import Mixup, apply, apply_reference

    g = torch.Generator(device="cuda").manual_seed(2)
    shape = (8, 4, 3, 64, 80) if clip else (8, 3, 64, 80)
    x = torch.rand(shape, device="cuda", generator=g).to(dtype)
    labels = np.arange(8) % 5
    # Draws cover mixup, cutmix and no-op samples.
    for seed in range(6):
        mx = Mixup(mode=mode, num_classes=5, switch_prob=0.5)
        a, ta = apply_reference(x, labels, mx, np.arange(8) + 100 * seed)
        b, tb = apply(x, labels, mx, np.arange(8) + 100 * seed)
        tol = 1e-6 if dtype == torch.float32 else 1e-2
        assert a.shape == b.shape and a.dtype == b.dtype
        assert (a.float() - b.float()).abs().max() <= tol, (
            mode,
            seed,
            (a.float() - b.float()).abs().max().item(),
        )
        assert torch.allclose(ta, tb)


_LUT_OPS = (
    "AutoContrast",
    "Equalize",
    "Invert",
    "PosterizeIncreasing",
    "SolarizeIncreasing",
    "SolarizeAdd",
)


@pytest.mark.parametrize("name", _LUT_OPS + ("BrightnessIncreasing",))
def test_rust_randaugment_lut_ops_equal_reference(name):
    """Each RandAugment LUT op from the executor == PIL's arithmetic in torch (apply_reference), on
    random, flat (one histogram bin) and few-valued (sparse histogram) images, magnitudes 0 ..
    10."""
    from forebay.randaugment import RandAugment, apply_reference

    g = torch.Generator(device="cuda").manual_seed(3)
    n = 24
    x = torch.randint(0, 256, (n, 3, 40, 52), device="cuda", dtype=torch.uint8, generator=g)
    # Flat.
    x[8:12] = x[8:12, :, :1, :1]
    # Four values per channel.
    x[12:16] = x[12:16] // 64 * 64
    ra = RandAugment(ops=(name,), n=1, m=10.0, mstd=float("inf"), p=1.0)
    pos = np.arange(n) * 11 + 7
    want = apply_reference(x, ra, pos).int()
    got = (A.fused(x, (ra,), pos) * 255).round().int()
    d = (want - got).abs()
    assert d.max().item() <= (0 if name in _LUT_OPS else 1), (name, d.max().item())


_EXEC_OPS = [
    (
        G.RandomScale((2**-0.2, 2**0.3), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        G.RandomCrop((200, 300)),
        G.HFlip(0.5),
        A.ColorJitter(0.4, 0.4, 0.4, 0.1),
        A.Normalize(),
    ),
    (
        G.RandomAffine(
            degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), p=0.8, fill=(124, 116, 104)
        ),
        A.RandomGrayscale(0.3),
        A.RandomGamma(),
        A.RandomErasing(0.5, mode=fb.EraseMode.PIXEL),
    ),
    (
        A.ColorJitter(0.2, 0.5, 0.0, 0.0),
        A.GaussianBlur(9, sigma=(0.5, 2.0), p=0.6),
        A.Normalize(),
        A.RandomErasing(0.6, mode=fb.EraseMode.RAND),
    ),
    (G.HFlip(0.5), A.RandomErasing(0.7, mode=fb.EraseMode.CONST, value=(0.1, 0.2, 0.3))),
    (
        G.RandomScale((2**-0.2, 2**0.3), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
        G.RandomCrop((200, 300)),
        A.ColorJitter(0.4, 0.4, 0.4, 0.1),
        A.Occlude(p=0.8, count=(1, 3), size=(20, 60)),
    ),
]


@pytest.mark.parametrize("ops", _EXEC_OPS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("frames", [1, 2])
def test_rust_executor_equals_reference(ops, dtype, frames):
    """forebay._forebay.AugmentExec == torchvision op by op (augment.reference), per column, for
    clips and bfloat16 outputs: float rounding, plus a resampled uint8 level where an FMA tips its
    rounding (affine)."""
    g = torch.Generator(device="cuda").manual_seed(4)
    n = 6
    x = torch.randint(
        0, 256, (n * frames, 3, 240, 320), device="cuda", dtype=torch.uint8, generator=g
    )
    pos = np.arange(n) * 3 + 11
    for column in (0, 1):
        a = A.reference(x, ops, pos, frames, column=column)
        b = A.fused(x, ops, pos, frames, dtype, column=column)
        assert a.shape == b.shape and b.dtype == dtype
        d = (a - b.float()).abs()
        # (float32: rounding through the fused colour ops, a tenth of a uint8 level after Normalize)
        tol = 2e-3 if dtype == torch.float32 else 2**-7 * max(1.0, a.abs().max().item())
        assert (d > tol).float().mean().item() < 2e-4, (column, d.max().item())


def test_rust_executor_strided_and_clip_inputs():
    """Strided images (made contiguous on the executor's stream) and clips [B, T, 3, H, W] (one draw
    per clip) give what their contiguous [B x T, 3, H, W] form does."""
    ops = _EXEC_OPS[0]
    g = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randint(0, 256, (4, 2, 240, 320, 3), device="cuda", dtype=torch.uint8, generator=g)
    # [B, T, 3, H, W], strided.
    clip = x.permute(0, 1, 4, 2, 3)
    flat = clip.reshape(8, 3, 240, 320).contiguous()
    pos = np.arange(4) * 5
    want = A.fused(flat, ops, pos, 2)
    got = A.fused(clip, ops, pos)
    assert got.shape == (4, 2, *want.shape[1:])
    assert torch.equal(got.reshape(want.shape), want)
    assert torch.equal(
        A.fused(flat.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2), ops, pos, 2), want
    )


def test_rust_randaugment_draws_equal_python():
    from forebay import _forebay
    from forebay.randaugment import NAMES, RandAugment, draws, draws_reference

    for ra in (
        RandAugment(),
        RandAugment(m=7, n=3, mstd=float("inf"), p=0.8),
        RandAugment(m=10, mstd=0.0, p=1.0),
    ):
        pos = np.arange(500) * 7 + 3
        oi, a = draws_reference(ra, pos)
        bi, ba = draws(ra, pos)
        assert np.array_equal(oi, bi) and np.array_equal(a, ba)
    assert len(NAMES) == 15


@pytest.mark.parametrize("frames", [1, 2])
def test_rust_randaugment_equals_reference(frames):
    """RandAugment (+ the fused ops after it) in the Rust executor == PIL's arithmetic in torch and
    torchvision after it (augment.reference): at most one uint8 level, rarely."""
    from forebay.randaugment import RandAugment

    g = torch.Generator(device="cuda").manual_seed(6)
    n = 16
    x = torch.randint(
        0, 256, (n * frames, 3, 96, 128), device="cuda", dtype=torch.uint8, generator=g
    )
    ops = (RandAugment(m=9, n=2, mstd=0.5, p=0.9), A.Normalize())
    for seed in range(4):
        pos = np.arange(n) * 5 + 100 * seed
        a = A.reference(x, ops, pos, frames)
        b = A.fused(x, ops, pos, frames)
        d = (a - b).abs()
        # One level, Normalize's std.
        assert (d > 1 / 255 / 0.224 + 1e-4).float().mean().item() < 1e-4, seed
