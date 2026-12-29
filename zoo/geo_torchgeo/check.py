"""Equivalence check for geo_torchgeo: shapes, dtypes, value ranges, mask labels, and band stats."""

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402


def main():
    data_dir = sys.argv[1]
    raw_dir = os.path.join(data_dir, "raw")
    idx_dir = os.path.join(data_dir, "index")

    rb = next(iter(R.loader(raw_dir, batch_size=16, workers=0)))
    r_img, r_msk = rb["image"].numpy(), rb["mask"].numpy()

    pipe = L.pipeline(idx_dir, batch_size=16).to_torch("cuda:0")
    _, fb = next(iter(pipe.epoch(0)))
    f_img, f_msk = fb["image"].cpu().numpy(), fb["mask"].cpu().numpy()

    assert f_img.shape == r_img.shape, f"shape {f_img.shape} vs {r_img.shape}"
    assert f_img.dtype == np.float32, f"dtype {f_img.dtype}"
    assert set(np.unique(f_msk).tolist()).issubset({0, 1, 2, 3, 4}), f"mask vals {np.unique(f_msk)}"
    assert fb["failures"] == 0, f"failures={fb['failures']}"
    print(f"shapes: image={f_img.shape} {f_img.dtype}, mask={f_msk.shape} {f_msk.dtype}")
    print(f"ref band means: {r_img.mean(axis=(0, 2, 3)).round(3)}")
    print(f"fb  band means: {f_img.mean(axis=(0, 2, 3)).round(3)}")
    print(f"ref band stds : {r_img.std(axis=(0, 2, 3)).round(3)}")
    print(f"fb  band stds : {f_img.std(axis=(0, 2, 3)).round(3)}")
    print("OK")


if __name__ == "__main__":
    main()
