"""forebay.geometric on synthetic targets with known answers (CPU torch)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import forebay as fb  # noqa: E402
from forebay.geometric import HFlip, RandomScaleCrop, VFlip, apply, params  # noqa: E402


def batch(B=16, H=120, W=200):
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    img = (
        torch.stack([xx, yy, torch.zeros_like(xx)]).to(torch.uint8)[None].repeat(B, 1, 1, 1)
    )  # NCHW
    # A float coordinate image (depth role keeps values): exact source x / y.
    coords = torch.stack([xx, yy], -1).float()[None].repeat(B, 1, 1, 1) + 0.5  # NHWC, pixel centres
    flow = torch.zeros(B, H, W, 2)
    flow[..., 0], flow[..., 1] = 1.0, 2.0
    mask = ((xx // 10 + yy // 10) % 2).to(torch.uint8)[None].repeat(B, 1, 1)
    pts = torch.tensor([[30.5, 40.5], [100.5, 60.5], [150.5, 20.5]])[None].repeat(B, 1, 1)
    boxes = torch.tensor([[20.0, 30.0, 60.0, 70.0]])[None].repeat(B, 1, 1)
    return {
        "image": img,
        "cx": coords[..., 0],
        "cy": coords[..., 1],
        "flow": flow,
        "mask": mask,
        "pts": pts,
        "boxes": boxes,
        "draw": list(range(100, 100 + B)),
    }


TARGETS = {
    "image": fb.Role.IMAGE,
    "cx": fb.Role.DEPTH,
    "cy": fb.Role.DEPTH,
    "flow": fb.Role.VECTOR_FIELD,
    "mask": fb.Role.MASK,
    "pts": fb.Role.POINTS,
    "boxes": fb.Role.BOXES,
}
OPS = (RandomScaleCrop((64, 96), scale=(-0.2, 0.4)), HFlip(0.5), VFlip(0.5))


def test_consistent_roles():
    b = batch()
    out = apply(b, OPS, TARGETS)
    pr = params(OPS, b["draw"], 120, 200)
    assert out["image"].shape == (16, 3, 64, 96) and out["flow"].shape == (16, 64, 96, 2)
    assert out["image"].dtype == torch.uint8 and set(torch.unique(out["mask"]).tolist()) <= {0, 1}
    for i in range(16):
        cx, cy = out["cx"][i], out["cy"][i]
        # The source x along an output row moves 1 / sx per pixel, sign by the flip.
        slope_x = (cx[32, 60] - cx[32, 20]).item() / 40
        slope_y = (cy[50, 48] - cy[10, 48]).item() / 40
        assert np.isclose(slope_x, pr["fx"][i] / (pr["sw"][i] / 200), rtol=1e-3)
        assert np.isclose(slope_y, pr["fy"][i] / (pr["sh"][i] / 120), rtol=1e-3)
        # Flow (1, 2) scaled by the resize and signed by the flips.
        f = out["flow"][i, 10:50, 10:80]
        assert torch.allclose(
            f[..., 0], torch.tensor(pr["sx"][i] * pr["fx"][i], dtype=torch.float32), atol=1e-4
        )
        assert torch.allclose(
            f[..., 1], torch.tensor(2 * pr["sy"][i] * pr["fy"][i], dtype=torch.float32), atol=1e-4
        )
        # Points land where the coordinate image says they came from.
        for (px, py), (sx_, sy_) in zip(out["pts"][i].tolist(), b["pts"][i].tolist()):
            u, v = int(px), int(py)
            if 0 <= u < 96 and 0 <= v < 64:
                assert abs(cx[v, u].item() - sx_) < 1.0 / min(1, pr["sw"][i] / 200) + 1e-3
                assert abs(cy[v, u].item() - sy_) < 1.0 / min(1, pr["sh"][i] / 120) + 1e-3
        x1, y1, x2, y2 = out["boxes"][i, 0].tolist()
        assert x1 <= x2 and y1 <= y2


def test_deterministic_by_draw_key():
    b = batch()
    a1, a2 = apply(b, OPS, TARGETS), apply(b, OPS, TARGETS)
    assert torch.equal(a1["image"], a2["image"]) and torch.equal(a1["flow"], a2["flow"])
    # A sample's draw depends on its draw key only, not its slot in the batch.
    perm = list(range(15, -1, -1))
    b2 = {k: (v[perm] if torch.is_tensor(v) else [v[j] for j in perm]) for k, v in b.items()}
    a3 = apply(b2, OPS, TARGETS)
    assert torch.equal(a3["image"], a1["image"][perm])
    other = {**b, "draw": [d + 1 for d in b["draw"]]}
    assert not torch.equal(apply(other, OPS, TARGETS)["image"], a1["image"])
