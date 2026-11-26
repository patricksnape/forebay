"""The official AVA-256 loader, run as-is: facebookresearch/ava-256 data/ava_dataset.py
SingleCaptureDataset (pillow-avif + zipp + plyfile; CC-BY-NC data, MIT code), cloned to
SOTA_DIR/ava-256. fetch_data_from_disk(frame, camera) is the per-sample loader
(__getitem__ = it over (frame, camera) frame-major)."""
import os
import sys

REPO = os.path.join(os.path.expanduser("~"), ".cache", "claude-scratch", "sota", "ava-256")


def dataset(capture_dir, cameras, downsample=4):
    sys.path.insert(0, REPO)
    from data.ava_dataset import SingleCaptureDataset
    from data.utils import MugsyCapture

    parts = os.path.basename(os.path.dirname(capture_dir.rstrip("/"))).split("--")
    cap = MugsyCapture(mcd=parts[0], mct=parts[1], sid=parts[2])
    return SingleCaptureDataset(cap, capture_dir, downsample=downsample, cameras_specified=list(cameras))
