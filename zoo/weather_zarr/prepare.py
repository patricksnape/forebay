"""Prepare a synthetic WeatherBench/Aurora-like Zarr v3 atmospheric array [T, C, H, W] float32 (bytes + zstd).
python zoo/weather_zarr/prepare.py OUT_DIR [--steps 256] [--channels 8] [--lat 181] [--lon 360]"""

import argparse
import os

import numpy as np
import zarr
from zarr.codecs import BytesCodec, ZstdCodec

import forebay


def generate(out_dir: str, steps: int = 256, channels: int = 8, lat: int = 181, lon: int = 360) -> None:
    store_dir = os.path.join(out_dir, "store.zarr")
    store_path = os.path.join(store_dir, "era5")
    os.makedirs(store_dir, exist_ok=True)
    # Chunked [4, C, lat, lon] with bytes + zstd — matches forebay.index.zarr's supported codec chain
    arr = zarr.create_array(
        store_path,
        shape=(steps, channels, lat, lon),
        chunks=(4, channels, lat, lon),
        dtype="float32",
        serializer=BytesCodec(),
        compressors=[ZstdCodec(level=1)],
        overwrite=True,
    )
    rng = np.random.default_rng(0)
    yy = np.linspace(-1.0, 1.0, lat, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 2.0 * np.pi, lon, dtype=np.float32)[None, :]
    for t in range(steps):
        phase = t * 0.1
        frame = np.empty((channels, lat, lon), dtype=np.float32)
        for c in range(channels):
            wave = np.sin(xx * (1 + c % 3) + phase) * np.cos(yy * np.pi * (0.5 + 0.1 * c))
            frame[c] = (wave * (10.0 + c) + 270.0 + rng.normal(0.0, 0.25, (lat, lon))).astype(np.float32)
        arr[t] = frame

    idx_dir = os.path.join(out_dir, "index")
    forebay.index.zarr(idx_dir, store_dir, "era5", overwrite=True)
    print(f"Prepared Zarr v3 array ({steps}, {channels}, {lat}, {lon}) float32 in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--channels", type=int, default=8)
    p.add_argument("--lat", type=int, default=181)
    p.add_argument("--lon", type=int, default=360)
    args = p.parse_args()
    generate(args.out_dir, steps=args.steps, channels=args.channels, lat=args.lat, lon=args.lon)
