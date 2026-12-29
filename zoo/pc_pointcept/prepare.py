"""Prepare synthetic variable-length binary little-endian PLY point clouds for pc_pointcept.
python zoo/pc_pointcept/prepare.py OUT_DIR [--n 128] [--min-pts 4096] [--max-pts 16384]"""

import argparse
import os

import numpy as np

import forebay


def write_ply(path: str, pts: np.ndarray, intensity: np.ndarray) -> None:
    n = pts.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float intensity\n"
        "end_header\n"
    ).encode("ascii")
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<f4")])
    rec["x"] = pts[:, 0]
    rec["y"] = pts[:, 1]
    rec["z"] = pts[:, 2]
    rec["i"] = intensity
    with open(path, "wb") as f:
        f.write(header)
        f.write(rec.tobytes())


def generate(out_dir: str, n: int = 128, min_pts: int = 4096, max_pts: int = 16384, seed: int = 0) -> None:
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for i in range(n):
        m = int(rng.integers(min_pts, max_pts + 1))
        pts = rng.normal(0.0, 2.0, size=(m, 3)).astype(np.float32)
        intensity = rng.uniform(0.0, 1.0, size=(m,)).astype(np.float32)
        p = os.path.join(raw_dir, f"cloud_{i:04d}.ply")
        write_ply(p, pts, intensity)
        paths.append(p)

    idx_dir = os.path.join(out_dir, "index")
    forebay.index.files(idx_dir, paths, column="cloud", overwrite=True)
    print(f"Prepared {n} binary PLY point clouds ({min_pts}..{max_pts} pts) in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--min-pts", type=int, default=4096)
    p.add_argument("--max-pts", type=int, default=16384)
    args = p.parse_args()
    generate(args.out_dir, n=args.n, min_pts=args.min_pts, max_pts=args.max_pts)
