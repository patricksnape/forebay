"""forebay on the AVA-256 capture as-is (prepare.py: byte ranges in its zips): the camera AVIF and the
frame's average-texture AVIF through two image lanes (decoded whole: libdav1d + YUV -> RGB, as
libavif), the mesh vertices through a tensor lane (raw float32 past the PLY header), pose and camera
index as fields; a .map stage does the official loader's per-sample algebra on the GPU (camera
position / rotation in head coordinates, intrinsics at the downsample, normalisation)."""
import json
import os

import numpy as np
import torch

import forebay
from PIL import Image

NV = 7306


class AvaMap:
    def __init__(self, capture_dir, cameras, downsample=4):
        krt = {k["cameraId"]: k for k in json.load(open(os.path.join(capture_dir, "camera_calibration.json")))["KRT"]}
        rot, pos, focal, pp = [], [], [], []
        for c in cameras:
            K = np.array(krt[c]["K"]).T
            RT = np.array(krt[c]["T"])[:4, :3].T  # 3 x 4 extrinsics (the official load_camera_calibration)
            rot.append(RT[:3, :3])
            pos.append(-RT[:3, :3].T @ RT[:3, 3])
            focal.append(np.diag(K[:2, :2]) / downsample)
            pp.append(K[:2, 2] / downsample)
        T = lambda a: torch.as_tensor(np.asarray(a, np.float32), device="cuda")  # noqa: E731
        self.rot, self.pos, self.focal, self.pp = T(rot), T(pos), T(focal), T(pp)
        d = capture_dir
        tm = np.asarray(Image.open(os.path.join(d, "uv_image", "color_mean.png")), dtype=np.float32)
        self.texmean = T(tm.transpose(2, 0, 1).copy())
        self.texstd = float(np.genfromtxt(os.path.join(d, "uv_image", "color_variance.txt")) ** 0.5)
        self.vertmean = T(np.load(os.path.join(d, "kinematic_tracking", "registration_vertices_mean.npy")))
        self.vertstd = float(np.genfromtxt(os.path.join(d, "kinematic_tracking", "registration_vertices_variance.txt")) ** 0.5)

    def __call__(self, b):
        cam = b["camera"].long().cuda()
        hp = torch.stack([b[f"pose{k}"] for k in range(12)], 1).cuda().view(-1, 3, 4)
        R, t = hp[:, :, :3], hp[:, :, 3]
        out = dict(b)
        out["camrot"] = (R.transpose(1, 2) @ self.rot[cam].transpose(1, 2)).transpose(1, 2)
        out["campos"] = (R.transpose(1, 2) @ (self.pos[cam] - t).unsqueeze(-1)).squeeze(-1)
        out["focal"], out["princpt"] = self.focal[cam], self.pp[cam]
        out["headpose"] = hp
        out["image"] = b["image"].float()
        out["avgtex"] = (b["avgtex"].float() - self.texmean) / self.texstd
        out["verts"] = (b["verts"] - self.vertmean) / self.vertstd
        return out


def pipeline(index_uri, capture_dir, cameras, batch=16, seed=0, size=(1024, 667)):
    return (forebay.Pipeline(forebay.Plan(forebay.Dataset(index_uri), batch=batch, seed=seed))
            .image(column="image", size=size, crop=forebay.Crop.NONE, flip=False)
            .image(column="avgtex", size=(1024, 1024), crop=forebay.Crop.NONE, flip=False)
            .tensor("verts", forebay.DType.FLOAT32, (NV, 3))
            .fields("camera", "frame", *[f"pose{k}" for k in range(12)])
            .map(AvaMap(capture_dir, cameras)))
