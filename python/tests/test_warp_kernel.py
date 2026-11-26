"""forebay.warp's fused kernels equal the reference paths (grid_sample; slice-filled boxes)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import forebay.augment as A  # noqa: E402
import forebay.geometric as G  # noqa: E402

OPS = [
    (G.RandomScaleCrop((200, 300), scale=(-0.2, 0.6)), G.HFlip(0.5), G.VFlip(0.3)),
    (G.RandomAffine(degrees=20, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=(-5, 5, -3, 3), p=0.8,
                    fill=(124, 116, 104)), G.HFlip(0.5)),
    (G.RandomScaleCrop((180, 260)), G.RandomAffine(degrees=10, dist="normal", translate=(0.05, 0.05), scale=0.1)),
]


@pytest.mark.parametrize("ops", OPS)
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
def test_warp_equals_grid_sample(ops, layout):
    g = torch.Generator(device="cuda").manual_seed(0)
    B, H, W = 5, 240, 320
    img = torch.randint(0, 256, (B, 3, H, W), device="cuda", dtype=torch.uint8, generator=g)
    flow = torch.randn((B, H, W, 3), device="cuda", generator=g) * 10  # (u, v, valid-like channel)
    mask = torch.randint(0, 5, (B, H, W), device="cuda", dtype=torch.int64, generator=g)
    depth = torch.rand((B, 1, H, W), device="cuda", generator=g).half()
    if layout == "nhwc":
        img = img.permute(0, 2, 3, 1).contiguous()
    batch = {"img": img, "flow": flow, "mask": mask, "depth": depth, "position": np.arange(B) * 7 + 3}
    roles = {"img": "image", "flow": "vector_field", "mask": "mask", "depth": "depth"}
    want = G.apply(dict(batch), ops, roles, 11, native=False)
    got = G.apply(dict(batch), ops, roles, 11, native=True)
    for c in roles:
        a, b = want[c], got[c]
        assert a.shape == b.shape and a.dtype == b.dtype, c
        d = (a.float() - b.float()).abs()
        if c == "img":
            assert d.max() <= 1 and d.mean() < 1e-3, (c, d.max().item(), d.mean().item())
        elif c == "mask":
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
