"""The Rust executors and fused kernels equal the reference paths (torch; slice-filled boxes)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import forebay.augment as A  # noqa: E402
import forebay.geometric as G  # noqa: E402

OPS = [
    (G.RandomScaleCrop((200, 300), scale=(-0.2, 0.6)), G.HFlip(0.5, pairs=((0, 1), (2, 4))), G.VFlip(0.3)),
    (G.RandomAffine(degrees=20, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=(-5, 5, -3, 3), p=0.8,
                    fill=(124, 116, 104)), G.HFlip(0.5)),
    (G.RandomScaleCrop((180, 260)), G.RandomAffine(degrees=10, dist="normal", translate=(0.05, 0.05), scale=0.1)),
]


@pytest.mark.parametrize("ops", OPS)
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
def test_geometric_exec_equals_reference(ops, layout):
    """forebay._forebay.GeometricExec (every role, from Rust) == apply_reference (torch)."""
    g = torch.Generator(device="cuda").manual_seed(0)
    B, H, W = 5, 240, 320
    img = torch.randint(0, 256, (B, 3, H, W), device="cuda", dtype=torch.uint8, generator=g)
    flow = torch.randn((B, H, W, 3), device="cuda", generator=g) * 10  # (u, v, valid-like channel)
    mask = torch.randint(0, 5, (B, H, W), device="cuda", dtype=torch.int64, generator=g)
    valid = torch.rand((B, H, W), device="cuda", generator=g) > 0.5
    depth = torch.rand((B, 1, H, W), device="cuda", generator=g).half()
    clip = torch.rand((B, 2, 3, H, W), device="cuda", generator=g)
    pts = torch.rand((B, 6, 3), device="cuda", generator=g) * torch.tensor([W, H, 1.0], device="cuda")
    boxes = torch.rand((B, 4, 5), device="cuda", generator=g) * 100
    boxes[..., 2:4] += boxes[..., 0:2]
    K = torch.tensor([[300.0, 0, W / 2], [0, 310.0, H / 2], [0, 0, 1]], device="cuda").repeat(B, 1, 1)
    if layout == "nhwc":
        img = img.permute(0, 2, 3, 1).contiguous()
    batch = {"img": img, "flow": flow, "mask": mask, "valid": valid, "depth": depth, "clip": clip, "pts": pts,
             "boxes": boxes, "K": K, "position": np.arange(B) * 7 + 3}
    roles = {"img": "image", "flow": "vector_field", "mask": "mask", "valid": "mask", "depth": "depth",
             "clip": "image", "pts": "points", "boxes": "boxes", "K": "intrinsics"}
    want = G.apply_reference(dict(batch), ops, roles, 11)
    got = G.apply(dict(batch), ops, roles, 11)
    for c in roles:
        a, b = want[c], got[c]
        assert a.shape == b.shape and a.dtype == b.dtype, c
        d = (a.float() - b.float()).abs()
        if c == "img":
            assert d.max() <= 1 and d.mean() < 1e-3, (c, d.max().item(), d.mean().item())
        elif c in ("mask", "valid"):
            assert (d > 0).float().mean() < 1e-4, c  # (nearest: a tie can round either way)
        else:
            assert d.max() < 2e-3 * max(1.0, a.float().abs().max().item()), (c, d.max().item())


def test_fill_boxes_equals_slices():
    g = torch.Generator(device="cuda").manual_seed(1)
    y = torch.rand((4, 3, 100, 120), device="cuda", generator=g)
    boxes = np.array([[[10, 20, 30, 40], [0, 0, 0, 0]], [[50, 90, 70, 60], [5, 5, 10, 10]],
                      [[0, 0, 0, 0], [0, 0, 0, 0]], [[95, 115, 20, 20], [0, 0, 0, 0]]], np.int64)
    a = A._occlude_py(y.clone(), boxes)
    b = A._occlude(y.clone(), boxes)
    assert torch.equal(a, b)
    # Clips: frames share their clip's boxes.
    y2 = torch.rand((8, 3, 100, 120), device="cuda", generator=g)
    assert torch.equal(A._occlude_py(y2.clone(), boxes, 2), A._occlude(y2.clone(), boxes, 2))


@pytest.mark.parametrize("mode", ["batch", "pair", "elem"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("clip", [False, True])
def test_rust_mixup_equals_reference(mode, dtype, clip):
    """forebay._forebay.MixupExec (draws, mix and targets from Rust) == apply_reference (torch)."""
    from forebay.mixup import Mixup, apply, apply_reference

    g = torch.Generator(device="cuda").manual_seed(2)
    shape = (8, 4, 3, 64, 80) if clip else (8, 3, 64, 80)
    x = torch.rand(shape, device="cuda", generator=g).to(dtype)
    labels = np.arange(8) % 5
    for seed in range(6):  # (draws cover mixup, cutmix and no-op samples)
        mx = Mixup(mode=mode, num_classes=5, switch_prob=0.5)
        a, ta = apply_reference(x, labels, mx, seed, np.arange(8) + 100 * seed)
        b, tb = apply(x, labels, mx, seed, np.arange(8) + 100 * seed)
        tol = 1e-6 if dtype == torch.float32 else 1e-2
        assert a.shape == b.shape and a.dtype == b.dtype
        assert (a.float() - b.float()).abs().max() <= tol, (mode, seed, (a.float() - b.float()).abs().max().item())
        assert torch.allclose(ta, tb)


def test_randaugment_lut_kernel_equals_torch():
    from forebay.randaugment import _LUT_OPS, _luts, _luts_fused

    rng = np.random.default_rng(3)
    names, args, hists = [], [], []
    for nm in list(_LUT_OPS) + ["", "BrightnessIncreasing"]:
        for _ in range(12):
            names.append(nm)
            args.append(float(rng.integers(0, 256)) if nm != "PosterizeIncreasing" else float(rng.integers(0, 9)))
            kind = rng.integers(0, 4)
            h = np.zeros((4, 256), np.int32)
            if kind == 0:
                h[:] = rng.integers(0, 50, (4, 256))
            elif kind == 1:  # one bin per channel (AutoContrast / Equalize: identity)
                h[np.arange(4), rng.integers(0, 256, 4)] = 1000
            elif kind == 2:  # sparse
                idx = rng.integers(0, 256, (4, 5))
                for c in range(4):
                    h[c, idx[c]] = rng.integers(1, 9000, 5)
            hists.append(h)
    h = torch.as_tensor(np.stack(hists), device="cuda")
    a = torch.as_tensor(np.asarray(args, np.float64), device="cuda")
    want = _luts(h, names, a).to(torch.uint8)
    got = _luts_fused(h, names, a)
    bad = (want != got).any(-1).any(-1).nonzero().flatten().tolist()
    assert not bad, [(names[i], args[i]) for i in bad[:5]]


_EXEC_OPS = [
    (G.RandomScaleCrop((200, 300), scale=(-0.2, 0.3)), G.HFlip(0.5), A.ColorJitter(0.4, 0.4, 0.4, 0.1), A.Normalize()),
    (G.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), p=0.8, fill=(124, 116, 104)),
     A.RandomGrayscale(0.3), A.RandomGamma(), A.RandomErasing(0.5, mode="pixel")),
    (A.ColorJitter(0.2, 0.5, 0.0, 0.0), A.GaussianBlur(9, (0.5, 2.0), 0.6), A.Normalize(), A.RandomErasing(0.6, mode="rand")),
    (G.HFlip(0.5), A.RandomErasing(0.7, mode="const", value=(0.1, 0.2, 0.3))),
    (G.RandomScaleCrop((200, 300), scale=(-0.2, 0.3)), A.ColorJitter(0.4, 0.4, 0.4, 0.1),
     A.Occlude(p=0.8, count=(1, 3), size=(20, 60))),
]


@pytest.mark.parametrize("ops", _EXEC_OPS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("frames", [1, 2])
def test_rust_executor_equals_python_launch(ops, dtype, frames):
    """forebay._forebay.AugmentExec (draws + kernels launched from Rust) == the same Triton kernels
    launched from Python, to float rounding: the JIT build specialises on argument values (sizes
    divisible by 16) and the prebuilt one is generic, so contractions can differ (measured: <= 4e-5
    on float32 values in [0, 1]; one bf16 step)."""
    g = torch.Generator(device="cuda").manual_seed(4)
    n = 6
    x = torch.randint(0, 256, (n * frames, 3, 240, 320), device="cuda", dtype=torch.uint8, generator=g)
    pos = np.arange(n) * 3 + 11
    for column in (0, 1):
        a = A._fused_py(x, ops, 9, pos, frames, dtype, column=column)
        b = A.fused(x, ops, 9, pos, frames, dtype, column=column)
        assert a.shape == b.shape and a.dtype == b.dtype
        d = (a.float() - b.float()).abs().max().item()
        assert d <= (1e-4 if dtype == torch.float32 else 2 ** -5), (column, d)


def test_rust_randaugment_draws_equal_python():
    from forebay import _forebay
    from forebay.randaugment import NAMES, RandAugment, _native_ra, draws

    for ra in (RandAugment(), RandAugment(m=7, n=3, mstd=float("inf"), p=0.8), RandAugment(m=10, mstd=0.0, p=1.0)):
        pos = np.arange(500) * 7 + 3
        oi, a = draws(ra, 21, pos)
        bi, ba = _forebay.randaugment_draws(_native_ra(ra), 21, pos.tolist())
        assert np.array_equal(oi, np.frombuffer(bi[0], bi[1]).reshape(bi[2]))
        assert np.array_equal(a, np.frombuffer(ba[0], ba[1]).reshape(ba[2]))
    assert len(NAMES) == 15


@pytest.mark.parametrize("frames", [1, 2])
def test_rust_randaugment_equals_python_launch(frames):
    """RandAugment (+ the fused ops after it) in the Rust executor == the Python launch."""
    from forebay.randaugment import RandAugment

    g = torch.Generator(device="cuda").manual_seed(6)
    n = 16
    x = torch.randint(0, 256, (n * frames, 3, 96, 128), device="cuda", dtype=torch.uint8, generator=g)
    ops = (RandAugment(m=9, n=2, mstd=0.5, p=0.9), A.Normalize())
    for seed in range(4):
        pos = np.arange(n) * 5 + 100 * seed
        a = A._fused_py(x, ops, seed, pos, frames)
        b = A.fused(x, ops, seed, pos, frames)
        assert (a - b).abs().max().item() <= 1e-4, seed
