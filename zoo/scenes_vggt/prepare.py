"""Index WildRGB-D scenes in place, one row per frame: the image and the depth map where they are, and what VGGT's loader
works out per frame. That is the camera (OUT/cameras: 12 numbers of the camera-from-world matrix, then 9 of the
intrinsics), the principal point, and the depth above which VGGT drops a pixel, its map's 98th percentile.
python zoo/scenes_vggt/prepare.py SCENES_DIR OUT  (SCENES_DIR/<scene>/{rgb,depth}/*.png, metadata, cam_poses.txt)"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

import forebay


def cameras(scene: str) -> tuple[list[int], np.ndarray, np.ndarray]:
    """The scene's frame numbers, camera-from-world matrices [F, 3, 4] and intrinsics [3, 3]."""
    with open(os.path.join(scene, "metadata")) as f:
        K = np.asarray(json.load(f)["K"], np.float64).reshape(3, 3).T
    poses = np.loadtxt(os.path.join(scene, "cam_poses.txt"), ndmin=2)
    return poses[:, 0].astype(int).tolist(), np.linalg.inv(poses[:, 1:].reshape(-1, 4, 4))[:, :3], K


def farthest(path: str) -> float:
    return float(np.percentile(np.asarray(Image.open(path)).astype(np.float64), 98))


def main(scenes: str, out: str) -> None:
    os.makedirs(os.path.join(out, "cameras"), exist_ok=True)
    rows: dict[str, list] = {c: [] for c in ("image", "depth", "extrinsic", "K", "scene", "frame", "cx", "cy")}
    for name in sorted(os.listdir(scenes)):
        frames, extrinsics, K = cameras(os.path.join(scenes, name))
        path = os.path.join(out, "cameras", f"{name}.bin")
        np.concatenate([extrinsics.reshape(-1, 12), np.tile(K.reshape(1, 9), (len(frames), 1))], 1).astype(
            np.float32).tofile(path)
        for i, f in enumerate(frames):
            for c, v in (("image", os.path.join(scenes, name, "rgb", f"{f:05d}.png")),
                         ("depth", os.path.join(scenes, name, "depth", f"{f:05d}.png")),
                         ("extrinsic", (path, i * 84, 48)), ("K", (path, i * 84 + 48, 36)),
                         ("scene", name), ("frame", f), ("cx", K[0, 2]), ("cy", K[1, 2])):
                rows[c].append(v)
    with ThreadPoolExecutor() as pool:
        rows["far"] = list(pool.map(farthest, rows["depth"]))
    raw = lambda *shape: forebay.index.File(kind=forebay.kinds.Kind(forebay.Codec.RAW, forebay.DType.FLOAT32, shape))
    forebay.index.table(os.path.join(out, "index"), rows, overwrite=True,
                        file_columns={"image": forebay.index.File(), "depth": forebay.index.File(),
                                      "extrinsic": raw(3, 4), "K": raw(3, 3)})
    print(f"{len(rows['image'])} frames of {len(set(rows['scene']))} scenes")


if __name__ == "__main__":
    main(*sys.argv[1:3])
