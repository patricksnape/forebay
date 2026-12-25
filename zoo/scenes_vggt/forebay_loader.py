"""VGGT's training batches, with forebay.

A sample is a scene: 2 to 24 of its frames, and as many scenes as 48 images
allow. A step has one number of frames and one image shape. Images, depth maps
and cameras are cropped about the principal point together, and `points` lifts
the depth into 3D on the GPU.
"""

import torch

import forebay

WIDTH, PATCH = 518, 14
FRAMES, MAX_IMAGES = (2, 24), 48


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
        .map(points)
    )
