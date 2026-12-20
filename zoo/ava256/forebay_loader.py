"""The AVA-256 codec-avatar decoder input, loaded with forebay from the
capture's zips as they are.

prepare.py indexes the zips' members by byte range, so nothing is extracted. Two
image engines decode the camera image and the frame's average texture (both AVIF,
decoded whole with libdav1d and a YUV -> RGB conversion as libavif does it). A
tensor engine reads the mesh vertices as raw float32 data past the PLY header, and
the camera index and head pose pass through as fields. A map stage then does the
official loader's per-sample algebra on the GPU.
"""

import json
import os
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image

import forebay

# Vertices in the registered mesh.
NV = 7306


class AvaMap:
    """Map stage that does the official loader's per-sample algebra on the GPU.

    It adds the camera's rotation and position in head coordinates, the
    intrinsics at the downsample and the head pose, and normalises the average
    texture and the vertices by the capture's mean and standard deviation.
    """

    def __init__(
        self, capture_dir: str, cameras: Sequence[str], downsample: int = 4
    ) -> None:
        krt = {
            k["cameraId"]: k
            for k in json.load(
                open(os.path.join(capture_dir, "camera_calibration.json"))
            )["KRT"]
        }
        rot, pos, focal, pp = [], [], [], []
        for c in cameras:
            K = np.array(krt[c]["K"]).T
            # 3 x 4 extrinsics, as the official load_camera_calibration reads
            # them.
            RT = np.array(krt[c]["T"])[:4, :3].T
            rot.append(RT[:3, :3])
            pos.append(-RT[:3, :3].T @ RT[:3, 3])
            focal.append(np.diag(K[:2, :2]) / downsample)
            pp.append(K[:2, 2] / downsample)
        T = lambda a: torch.as_tensor(np.asarray(a, np.float32), device="cuda")
        self.rot, self.pos, self.focal, self.pp = (
            T(rot),
            T(pos),
            T(focal),
            T(pp),
        )
        d = capture_dir
        tm = np.asarray(
            Image.open(os.path.join(d, "uv_image", "color_mean.png")),
            dtype=np.float32,
        )
        self.texmean = T(tm.transpose(2, 0, 1).copy())
        self.texstd = float(
            np.genfromtxt(os.path.join(d, "uv_image", "color_variance.txt"))
            ** 0.5
        )
        self.vertmean = T(
            np.load(
                os.path.join(
                    d, "kinematic_tracking", "registration_vertices_mean.npy"
                )
            )
        )
        self.vertstd = float(
            np.genfromtxt(
                os.path.join(
                    d,
                    "kinematic_tracking",
                    "registration_vertices_variance.txt",
                )
            )
            ** 0.5
        )

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        cam = b["camera"].long().cuda()
        # The head pose is 12 float64 scalar fields, a 3 x 4 float32 matrix per
        # sample.
        hp = (
            torch.stack([b[f"pose{k}"] for k in range(12)], 1)
            .cuda()
            .float()
            .view(-1, 3, 4)
        )
        R, t = hp[:, :, :3], hp[:, :, 3]
        out = dict(b)
        out["camrot"] = (
            R.transpose(1, 2) @ self.rot[cam].transpose(1, 2)
        ).transpose(1, 2)
        out["campos"] = (
            R.transpose(1, 2) @ (self.pos[cam] - t).unsqueeze(-1)
        ).squeeze(-1)
        out["focal"], out["princpt"] = self.focal[cam], self.pp[cam]
        out["headpose"] = hp
        out["image"] = b["image"].float()
        out["avgtex"] = (b["avgtex"].float() - self.texmean) / self.texstd
        out["verts"] = (b["verts"] - self.vertmean) / self.vertstd
        return out


def pipeline(
    index_uri: str,
    capture_dir: str,
    cameras: Sequence[str],
    batch: int = 16,
    seed: int = 0,
    size: tuple[int, int] = (1024, 667),
) -> forebay.Pipeline:
    return (
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset(index_uri), global_batch_size=batch, seed=seed
            ),
            forebay.Image("image"),
            forebay.Image("avgtex"),
            forebay.Tensor("verts", dtype=forebay.DType.FLOAT32, shape=(NV, 3)),
            forebay.Fields("camera", "frame", *[f"pose{k}" for k in range(12)]),
        )
        .transform(forebay.Resize(size), columns=["image"])
        .transform(forebay.Resize((1024, 1024)), columns=["avgtex"])
        .map(AvaMap(capture_dir, cameras))
    )
