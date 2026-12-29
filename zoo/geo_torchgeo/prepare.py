"""Prepare synthetic Sentinel-2-like 4-band uint16 TIFF scenes + aligned uint8 land-cover masks for geo_torchgeo.
python zoo/geo_torchgeo/prepare.py OUT_DIR [--n 64] [--size 512]"""

import argparse
import os
import sys

import numpy as np
import tifffile
from PIL import Image

import forebay


def generate(out_dir: str, n: int = 64, size: int = 512, seed: int = 0) -> None:
    raw_dir = os.path.join(out_dir, "raw")
    img_dir = os.path.join(raw_dir, "images")
    msk_dir = os.path.join(raw_dir, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(msk_dir, exist_ok=True)

    rng = np.random.default_rng(seed)
    img_paths, msk_paths = [], []
    for i in range(n):
        # Smooth multi-band uint16 reflectance [200..9000] with distinct spectral signature per class
        yy, xx = np.mgrid[0:size, 0:size]
        cx = int(rng.integers(size // 4, 3 * size // 4))
        cy = int(rng.integers(size // 4, 3 * size // 4))
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        mask = np.zeros((size, size), dtype=np.uint8)
        mask[dist < size * 0.42] = 1
        mask[dist < size * 0.28] = 2
        mask[dist < size * 0.14] = 3
        mask[(xx + yy) % 128 < 24] = 4

        # 4 bands: R, G, B, NIR (uint16)
        base = np.array(
            [
                [400, 700, 1200, 300],   # water
                [600, 1400, 500, 4200],  # forest
                [1800, 1900, 1100, 3100],# crop
                [2600, 2400, 2300, 2500],# urban
                [1500, 1500, 1400, 1600],# road
            ],
            dtype=np.int32,
        )
        img = base[mask] + rng.integers(-150, 151, size=(size, size, 4), dtype=np.int32)
        img = np.clip(img, 0, 10000).astype(np.uint16)

        ip = os.path.join(img_dir, f"tile_{i:04d}.tif")
        mp = os.path.join(msk_dir, f"tile_{i:04d}.png")
        tifffile.imwrite(ip, img, photometric="rgb", extratags=[])
        Image.fromarray(mask, mode="L").save(mp)
        img_paths.append(ip)
        msk_paths.append(mp)

    idx_dir = os.path.join(out_dir, "index")
    forebay.index.table(
        idx_dir,
        {"image": img_paths, "mask": msk_paths},
        file_columns={"image": forebay.index.File(), "mask": forebay.index.File()},
        overwrite=True,
    )
    print(f"Prepared {n} 4-band uint16 TIFF tiles ({size}x{size}) in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--size", type=int, default=512)
    args = p.parse_args()
    generate(args.out_dir, n=args.n, size=args.size)
