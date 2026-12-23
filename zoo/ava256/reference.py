"""The official AVA-256 loader, run as-is: facebookresearch/ava-256 data/ava_dataset.py
SingleCaptureDataset (pillow-avif + zipp + plyfile; CC-BY-NC data, MIT code), cloned to
SOTA_DIR/ava-256. fetch_data_from_disk(frame, camera) is the per-sample loader
(__getitem__ = it over (frame, camera) frame-major).

Upstream (README.md links each line, and says where this differs):
https://github.com/facebookresearch/ava-256/tree/a9d2fbe85c2139d1c072212287b484309f3460e7
"""
import os
import sys

REPO = os.path.join(os.path.expanduser("~"), ".cache", "claude-scratch", "sota", "ava-256")


def dataset(capture_dir, cameras, downsample=4):
    """The official dataset over the (frame, camera) samples whose files all exist.

    The published capture lists frames that its zips do not hold (in 20230405--1635--AAN112: 5 of 5,022 frames have
    no mesh, texture or head pose, and 31 camera images are absent). The official loader logs each such sample and
    returns None; forebay's index (prepare.py) leaves them out. Both loaders read the same samples here, each with
    the official per-sample loader (`fetch_data_from_disk`)."""
    sys.path.insert(0, REPO)
    import zipfile

    from data.ava_dataset import SingleCaptureDataset
    from data.utils import MugsyCapture

    parts = os.path.basename(os.path.dirname(capture_dir.rstrip("/"))).split("--")
    cap = MugsyCapture(mcd=parts[0], mct=parts[1], sid=parts[2])
    ds = SingleCaptureDataset(cap, capture_dir, downsample=downsample, cameras_specified=list(cameras))

    def names(rel):
        return set(zipfile.ZipFile(os.path.join(capture_dir, rel)).namelist())

    mesh, tex, pose = (names(r) for r in ("kinematic_tracking/registration_vertices.zip", "uv_image/color.zip",
                                          "head_pose/head_pose.zip"))
    images = {c: names(f"image/cam{c}.zip") for c in ds.cameras}
    frames = list(ds.framelist["frame_id"])  # (the official getitem's frame-major order)
    samples = [(f, c) for f in frames for c in ds.cameras
               if f"{int(f):06d}.ply" in mesh and f"color/{int(f):06d}.avif" in tex and f"{int(f):06d}.txt" in pose
               and f"cam{c}/{int(f):06d}.avif" in images[c]]

    return Present(ds, samples)


class Present:
    """`official`'s samples restricted to `samples` ((frame, camera) pairs), each loaded by the official
    `fetch_data_from_disk`. Module level, so spawned DataLoader workers can unpickle it."""

    def __init__(self, official, samples):
        self.official, self.samples = official, samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.official.fetch_data_from_disk(*self.samples[i])
