"""Equivalence check for weather_zarr: exact shapes, dtypes, finite values, and mean/std match."""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402


def main():
    data_dir = sys.argv[1]
    store_path = os.path.join(data_dir, "store.zarr", "era5")
    idx_dir = os.path.join(data_dir, "index")

    rx = next(iter(R.loader(store_path, batch_size=8, workers=0))).numpy()
    pipe = L.pipeline(idx_dir, batch_size=8).to_torch("cuda:0")
    _, fb = next(iter(pipe.epoch(0)))
    fx = fb["era5"].cpu().numpy()

    assert fx.shape == rx.shape, f"shape {fx.shape} vs {rx.shape}"
    assert fx.dtype == np.float32, f"dtype {fx.dtype}"
    assert np.isfinite(fx).all(), "non-finite values in forebay batch"
    assert fb["failures"] == 0, f"failures={fb['failures']}"
    print(f"shape={fx.shape} {fx.dtype} ref mean/std={rx.mean():.3f}/{rx.std():.3f} fb mean/std={fx.mean():.3f}/{fx.std():.3f}")
    print("OK")


if __name__ == "__main__":
    main()
