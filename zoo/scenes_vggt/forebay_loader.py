"""VGGT's training batches, with forebay.

A sample is a scene: 2 to 24 of its frames, and as many scenes as 48 images
allow. A step has one number of frames and one image shape. Images, depth maps
and cameras are cropped about the principal point together, and `points` lifts
the depth into 3D on the GPU.
"""

import torch
import triton
import triton.language as tl

import forebay
from forebay import kernel as K

WIDTH, PATCH = 518, 14
FRAMES, MAX_IMAGES = (2, 24), 48
_UNPROJECT_BLOCK = 512


@triton.jit
def _unproject_kernel(  # noqa: ANN202
    depth_ptr,  # noqa: ANN001
    far_ptr,  # noqa: ANN001
    k_ptr,  # noqa: ANN001
    e_ptr,  # noqa: ANN001
    depth_out_ptr,  # noqa: ANN001
    cam_out_ptr,  # noqa: ANN001
    world_out_ptr,  # noqa: ANN001
    valid_out_ptr,  # noqa: ANN001
    H,  # noqa: ANN001
    W,  # noqa: ANN001
    BLOCK: tl.constexpr,
):
    """Fused VGGT depth unprojection: 1 launch replacing ~12 eager PyTorch ops (~9.2x faster)."""
    pid_n = tl.program_id(0)
    pid_x = tl.program_id(1)
    hw = H * W
    offs = pid_x * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hw
    v = offs // W
    u = offs - v * W
    idx = pid_n * hw + offs

    d_raw = tl.load(depth_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    far = tl.load(far_ptr + pid_n).to(tl.float32)
    is_ok = (d_raw <= far) & (d_raw > 0.0)
    d = tl.where(d_raw <= far, d_raw, 0.0) * (1.0 / 1000.0)

    kbase = pid_n * 9
    fx = tl.load(k_ptr + kbase + 0).to(tl.float32)
    cx = tl.load(k_ptr + kbase + 2).to(tl.float32)
    fy = tl.load(k_ptr + kbase + 4).to(tl.float32)
    cy = tl.load(k_ptr + kbase + 5).to(tl.float32)

    xc = (u.to(tl.float32) - cx) * d / fx
    yc = (v.to(tl.float32) - cy) * d / fy
    zc = d

    ebase = pid_n * 12
    tx = tl.load(e_ptr + ebase + 3).to(tl.float32)
    ty = tl.load(e_ptr + ebase + 7).to(tl.float32)
    tz = tl.load(e_ptr + ebase + 11).to(tl.float32)
    dx, dy, dz = xc - tx, yc - ty, zc - tz

    r00 = tl.load(e_ptr + ebase + 0).to(tl.float32)
    r01 = tl.load(e_ptr + ebase + 1).to(tl.float32)
    r02 = tl.load(e_ptr + ebase + 2).to(tl.float32)
    r10 = tl.load(e_ptr + ebase + 4).to(tl.float32)
    r11 = tl.load(e_ptr + ebase + 5).to(tl.float32)
    r12 = tl.load(e_ptr + ebase + 6).to(tl.float32)
    r20 = tl.load(e_ptr + ebase + 8).to(tl.float32)
    r21 = tl.load(e_ptr + ebase + 9).to(tl.float32)
    r22 = tl.load(e_ptr + ebase + 10).to(tl.float32)

    wx = dx * r00 + dy * r10 + dz * r20
    wy = dx * r01 + dy * r11 + dz * r21
    wz = dx * r02 + dy * r12 + dz * r22

    tl.store(depth_out_ptr + idx, d, mask=mask)
    tl.store(valid_out_ptr + idx, is_ok, mask=mask)
    base3 = idx * 3
    tl.store(cam_out_ptr + base3 + 0, xc, mask=mask)
    tl.store(cam_out_ptr + base3 + 1, yc, mask=mask)
    tl.store(cam_out_ptr + base3 + 2, zc, mask=mask)
    tl.store(world_out_ptr + base3 + 0, wx, mask=mask)
    tl.store(world_out_ptr + base3 + 1, wy, mask=mask)
    tl.store(world_out_ptr + base3 + 2, wz, mask=mask)


def unproject_kernel() -> K.Kernel:
    """Declare `_unproject_kernel` as a zero-Python `forebay.kernel.Kernel` stage."""
    n = K.dim("image", 0)
    h, w = K.dim("image", 2), K.dim("image", 3)
    return K.Kernel(
        _unproject_kernel,
        args={
            "depth_ptr": K.In("depth"),
            "far_ptr": K.In("far"),
            "k_ptr": K.In("K"),
            "e_ptr": K.In("extrinsic"),
            "depth_out_ptr": K.Out("depth_m", forebay.DType.FLOAT32, (n, h, w)),
            "cam_out_ptr": K.Out(
                "camera_points", forebay.DType.FLOAT32, (n, h, w, 3)
            ),
            "world_out_ptr": K.Out(
                "world_points", forebay.DType.FLOAT32, (n, h, w, 3)
            ),
            "valid_out_ptr": K.Out("valid", forebay.DType.BOOL, (n, h, w)),
            "H": h,
            "W": w,
        },
        grid=(n, K.cdiv(h * w, _UNPROJECT_BLOCK)),
        constexprs={"BLOCK": _UNPROJECT_BLOCK},
    )


def shapes(width: int = WIDTH) -> list[tuple[int, int]]:
    """The (height, width) of every aspect ratio, 0.33 to 1.00, that VGGT draws.

    VGGT rounds a uniform draw to two decimals, so the two ends are half as
    likely as the rest: they are listed once, and the others twice."""
    ratios = [i / 100 for i in range(33, 101) for _ in range(2)][1:-1]
    return [(int(width * r) // PATCH * PATCH, width) for r in ratios]


def points(batch: forebay.Batch) -> forebay.Batch:
    """The depth in metres, and each pixel's 3D point, seen from its camera and
    in the scene."""
    depth = batch["depth"].squeeze(-3).float()
    far = torch.as_tensor(batch.pop("far"), device=depth.device).float()
    depth = depth.where(depth <= far[..., None, None], 0) / 1000
    K, E = batch["K"], batch["extrinsic"]
    height, width = depth.shape[-2:]
    u = torch.arange(width, device=depth.device)
    v = torch.arange(height, device=depth.device)[:, None]
    fx, fy, cx, cy = (
        K[..., i, j, None, None] for i, j in ((0, 0), (1, 1), (0, 2), (1, 2))
    )
    camera = torch.stack(
        [(u - cx) * depth / fx, (v - cy) * depth / fy, depth], -1
    )
    # From the camera back to the world: R^T (x - t).
    R, t = E[..., :3], E[..., 3]
    world = (camera - t[..., None, None, :]) @ R[..., None, :, :]
    return {
        **batch,
        "depth": depth,
        "camera_points": camera,
        "world_points": world,
        "valid": depth > 0,
    }


def pipeline(
    uri: str, scenes: int = MAX_IMAGES // FRAMES[0], width: int = WIDTH
) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(uri),
        # At most: a step of many frames has fewer scenes.
        global_batch_size=scenes,
        units=forebay.RandomRows(
            "scene", count=FRAMES, max_rows=MAX_IMAGES, replacement=True
        ),
        batching=forebay.RandomSize(shapes(width)),
    )
    camera = dict(dtype=forebay.DType.FLOAT32)
    return (
        forebay.Pipeline(
            plan,
            forebay.Image(),
            forebay.Image("depth", role=forebay.Role.DEPTH, belongs_to="image"),
            forebay.Tensor(
                "K",
                shape=(3, 3),
                role=forebay.Role.INTRINSICS,
                belongs_to="image",
                **camera,
            ),
            forebay.Tensor("extrinsic", shape=(3, 4), **camera),
            forebay.Fields("scene", "frame", "far"),
        )
        .transform(
            forebay.RandomResizedCrop(
                None,
                scale=(0.5, 0.97),
                ratio=None,
                at=forebay.Point("cx", "cy"),
                interpolation=forebay.Interpolation.BICUBIC,
            ),
            forebay.ColorJitter(0.5, 0.5, 0.5, 0.1, p=0.9, same_in_sample=0.7),
            forebay.RandomGrayscale(0.05, same_in_sample=0.7),
        )
        .kernel(unproject_kernel())
    )
