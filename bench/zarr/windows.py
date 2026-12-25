"""Windows of a Zarr v3 array: forebay's window lane against xarray + dask, on the same windows in the same order.

    python bench/zarr/windows.py make --data DIR
    python bench/zarr/windows.py run --data DIR [--seconds 20] [--pool-mb 0 2048] [--threads 6]

`make` writes a synthetic ERA5-like store (one float32 variable `t2m` over time x lat x lon, 2920 x 181 x 360: a
smooth field plus noise, about 760 MB raw), chunked 24 x 91 x 90 and compressed with Zstandard (level 3) or Blosc
(LZ4, byte shuffle), and indexes overlapping windows of 24 x 64 x 64 at strides 12 x 32 x 32 with
`forebay.index.zarr`.

`run` times delivery for `--seconds` after a warm-up, warm page cache, batches of 32 windows in the plan's shuffled
order, on the host (NumPy):

- forebay: `forebay.Tensor("t2m")` over the indexed windows, with the decoded pool off and at `--pool-mb`. It prints windows/s, MB/s of
  windows, and the lane's counters per window: chunks the window overlaps, chunks read, pool hits, and stored bytes
  read per byte of window delivered;
- xarray + dask: `xr.open_zarr(store, chunks={})` (dask arrays on the store's chunks); each batch's 32 windows are
  selected with `isel` and computed together with `dask.compute` on the threaded scheduler, so chunks the batch's
  windows share are read and decoded once per batch.

The first batches of both are checked equal.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SHAPE = (2920, 181, 360)
CHUNKS = (24, 91, 90)
GRID_SIZE = (24, 64, 64)  # (time, lat, lon)
GRID_STRIDE = (12, 32, 32)
BATCH = 32


def make(data: Path, codec: str) -> None:
    import zarr
    from zarr.codecs import BloscCodec, ZstdCodec

    import forebay

    store = data / f"era5-{codec}.zarr"
    if not (store / "t2m" / "zarr.json").exists():
        comp = ZstdCodec(level=3) if codec == "zstd" else BloscCodec(cname="lz4", shuffle="shuffle")
        root = zarr.open_group(str(store), mode="w", zarr_format=3)
        a = root.create_array("t2m", shape=SHAPE, chunks=CHUNKS, dtype="float32", fill_value=0,
                              dimension_names=("time", "lat", "lon"), compressors=comp)
        lat = np.linspace(-90, 90, SHAPE[1], dtype=np.float32)[:, None]
        lon = np.linspace(0, 360, SHAPE[2], endpoint=False, dtype=np.float32)[None, :]
        rng = np.random.default_rng(0)
        for t0 in range(0, SHAPE[0], CHUNKS[0]):
            t = np.arange(t0, min(t0 + CHUNKS[0], SHAPE[0]), dtype=np.float32)[:, None, None]
            field = 288 - 30 * np.abs(lat) / 90 + 5 * np.sin(np.radians(lon) + t / 24)
            a[t0:t0 + len(t)] = (field + rng.normal(0, 0.5, (len(t), *SHAPE[1:]))).astype(np.float32)
    forebay.index.zarr(str(data / f"index-{codec}"), str(store), "t2m")
    print("ready:", store)


def _forebay(data: Path, codec: str, seconds: float, pool_mb: int, threads: int) -> dict[str, Any]:
    import forebay

    tuning = forebay.Tuning(python=forebay.tuning.Python(threads=threads, lookahead=8),
                            pools=forebay.tuning.Pools(decoded_pool_mb=pool_mb))
    plan = forebay.Plan(forebay.Dataset(str(data / f"index-{codec}")), global_batch_size=BATCH, seed=0,
                        units=forebay.Patches(GRID_SIZE, at=forebay.Grid(stride=GRID_STRIDE)))
    pipe = forebay.Pipeline(plan, forebay.Tensor("t2m")).to_numpy(tuning=tuning)
    it = pipe.steps()
    for _ in range(10):
        next(it)
    lane = pipe._state["stats"]["lanes"][0]
    c0 = dict(lane.counters())
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < seconds or n < 10 * BATCH:
        _, b = next(it)
        n += len(b["row"])
    dt = time.perf_counter() - t0
    c1 = dict(lane.counters())
    it.close()
    c = {k: c1[k] - c0[k] for k in c1}
    w = max(c["windows"], 1)
    return {"windows_per_s": n / dt, "mb_per_s": n * np.prod(GRID_SIZE) * 4 / dt / 1e6,
            "chunks_per_window": c["window_chunks"] / w, "reads_per_window": c["chunk_reads"] / w,
            "pool_hits_per_window": c["pool_hits"] / w,
            "read_bytes_per_window_byte": c["read_bytes"] / max(c["window_bytes"], 1)}


def _origins(data: Path, codec: str) -> list[list[tuple[int, int, int]]]:
    """The plan's batches of window origins, in delivery order (forebay's plan: the same windows for both)."""
    import forebay

    plan = forebay.Plan(forebay.Dataset(str(data / f"index-{codec}")), global_batch_size=BATCH, seed=0,
                        units=forebay.Patches(GRID_SIZE, at=forebay.Grid(stride=GRID_STRIDE)))
    pipe = forebay.Pipeline(plan, forebay.Fields("origin_time", "origin_lat", "origin_lon")).to_numpy()
    out = []
    for _, b in pipe.epoch(0):
        out.append(list(zip(b["origin_time"].tolist(), b["origin_lat"].tolist(), b["origin_lon"].tolist())))
    return out


def _xarray(data: Path, codec: str, seconds: float, threads: int) -> dict[str, Any]:
    import dask
    import xarray as xr

    da = xr.open_zarr(str(data / f"era5-{codec}.zarr"), chunks={}, consolidated=False)["t2m"]
    batches = _origins(data, codec)

    def batch(origins: list[tuple[int, int, int]]) -> np.ndarray:
        sel = [da.isel(time=slice(t, t + 24), lat=slice(a, a + 64), lon=slice(o, o + 64)).data for t, a, o in origins]
        return np.stack(dask.compute(*sel, scheduler="threads", num_workers=threads))

    for k in range(10):
        batch(batches[k])
    t0, n, k = time.perf_counter(), 0, 10
    while time.perf_counter() - t0 < seconds or n < 10 * BATCH:
        n += len(batch(batches[k % len(batches)]))
        k += 1
    dt = time.perf_counter() - t0
    return {"windows_per_s": n / dt, "mb_per_s": n * np.prod(GRID_SIZE) * 4 / dt / 1e6}


def _check(data: Path, codec: str) -> None:
    import xarray as xr

    import forebay

    da = xr.open_zarr(str(data / f"era5-{codec}.zarr"), chunks={}, consolidated=False)["t2m"]
    plan = forebay.Plan(forebay.Dataset(str(data / f"index-{codec}")), global_batch_size=BATCH, seed=0,
                        units=forebay.Patches(GRID_SIZE, at=forebay.Grid(stride=GRID_STRIDE)))
    pipe = forebay.Pipeline(plan, forebay.Tensor("t2m"), forebay.Fields("origin_time", "origin_lat", "origin_lon")).to_numpy()
    for _, (_, b) in zip(range(3), pipe.steps()):
        for i in range(len(b["row"])):
            t, a, o = int(b["origin_time"][i]), int(b["origin_lat"][i]), int(b["origin_lon"][i])
            want = da.isel(time=slice(t, t + 24), lat=slice(a, a + 64), lon=slice(o, o + 64)).values
            assert np.array_equal(b["t2m"][i], want), (t, a, o)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make", "run"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--codecs", nargs="+", default=["zstd", "blosc"])
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--pool-mb", type=int, nargs="+", default=[0, 2048])
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    a = ap.parse_args()
    a.data.mkdir(parents=True, exist_ok=True)
    for codec in a.codecs:
        if a.cmd == "make":
            make(a.data, codec)
            continue
        _check(a.data, codec)
        for pool in a.pool_mb:
            r = _forebay(a.data, codec, a.seconds, pool, a.threads)
            print(json.dumps({"codec": codec, "loader": "forebay", "pool_mb": pool, **r}), flush=True)
        r = _xarray(a.data, codec, a.seconds, a.threads)
        print(json.dumps({"codec": codec, "loader": "xarray+dask", **r}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
