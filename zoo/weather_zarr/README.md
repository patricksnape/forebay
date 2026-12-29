# Atmospheric Zarr v3 temporal windows (WeatherBench / Aurora pattern)

## Original loader

Models reading contiguous temporal windows `[WIN, C, H, W]` (`float32`) from a chunked Zarr v3 array (`[T, C, H, W]`, `bytes` + `zstd` level 1, chunks `(4, C, H, W)`). `reference.py` reads through `zarr` in PyTorch DataLoader workers; `reference_optimized.py` reads chunks directly with `zstandard` and keeps a 16-chunk per-worker LRU cache.

## Forebay pipeline

`forebay.index.zarr` indexes the Zarr v3 store in place. The pipeline uses `forebay.Patches((WIN, 8, 181, 360), at=forebay.Grid(stride=(1, 8, 181, 360)))` with `forebay.Tensor("era5")` (`global_batch_size=8`).

## Data

    python zoo/weather_zarr/prepare.py OUT_DIR [--steps 256] [--channels 8] [--lat 181] [--lon 360]

Generates a synthetic `(256, 8, 181, 360)` `float32` Zarr v3 atmospheric array at `OUT_DIR/store.zarr/era5` and indexes it in place at `OUT_DIR/index`.

## Check

`python zoo/weather_zarr/check.py OUT_DIR`:

| | result |
|---|---|
| shape / dtype | `(8, WIN, 8, 181, 360)` `float32`, all finite |
| mean / std | matches `reference.py` |
| failures | 0 |

## Throughput

`bench.py OUT_DIR`; Ryzen 5 3600 (12 cores), RTX 2060 SUPER (8 GB), `B=8`, `ZOO_QUICK=1`, warm cache (~1.46 GB/s delivered to GPU):

| | samples/s | RAM / VRAM | first batch |
|---|---:|---:|---:|
| upstream default | 96 | 3.1 / 0.2 GB | 1.00 s |
| optimized torch (direct chunks + `zstandard` LRU) | 181 | 3.2 / 0.2 GB | 0.70 s |
| forebay default | 231 | 1.8 / 0.3 GB | 0.49 s |
| forebay tuned (`io.part_mb=1`) | **234** (×2.45 vs up / ×1.29 vs opt) | — | — |

Priming does not apply (`_grid` Zarr array read in place).

## Differences

- Upstream runs showed higher variance (`[165, 96, 94]`); the upgraded chunk-cache `optimized torch` baseline is tight (`[183, 181, 178]`).
- Forebay uses less memory (1.8 GB vs 3.2 GB RAM) than the optimized torch chunk cache.
- Zarr v2 (`.zarray`) support was added in commit `ce19de6a`; Zarr v3 `sharding_indexed`, `transpose`, NetCDF, and random windows (`Patches(..., per_row=...)`) are not yet implemented.
