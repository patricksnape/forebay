# Multi-band uint16 satellite imagery + land-cover mask (TorchGeo pattern)

## Original loader

Models TorchGeo's multi-spectral Sentinel-2 segmentation input: 4-band `uint16` GeoTIFF tiles (`R, G, B, NIR`, raw DN values) paired with `uint8` land-cover masks, random 256×256 crops, coherent horizontal flip, and normalization by raw DN channel statistics. `reference.py` uses `tifffile` + PIL in PyTorch DataLoader workers; `reference_optimized.py` reads tiles with vectorized NumPy and non-blocking CUDA transfers.

## Forebay pipeline

Zero-Python pipeline using `forebay.Patches((256, 256), per_row=1)`, `forebay.Image("image", pixels=forebay.Pixels(channels=None, dtype=forebay.DType.UINT16))`, `forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image")`, and `.transform(forebay.HFlip(0.5), forebay.Normalize(MEAN, STD, scale=1.0))`.

## Data

    python zoo/geo_torchgeo/prepare.py OUT_DIR [--n 64] [--size 512]

Generates 64 synthetic 4-band `uint16` TIFF tiles (`512×512`) and matching `uint8` PNG masks (`5` classes) and indexes them in place at `OUT_DIR/index`.

## Check

`python zoo/geo_torchgeo/check.py OUT_DIR`:

| | result |
|---|---|
| `image` | `(16, 4, 256, 256)` `float32`, raw-DN normalized (matches `reference.py` band means/stds) |
| `mask` | `(16, 256, 256)` labels subset of `{0, 1, 2, 3, 4}` |
| failures | 0 |

## Throughput

`bench.py OUT_DIR`; Ryzen 5 3600 (12 cores), RTX 2060 SUPER (8 GB), `B=16`, `ZOO_QUICK=1`, warm cache:

| | samples/s | RAM / VRAM | first batch (warm) |
|---|---:|---:|---:|
| upstream default (12 w, pf 4) | 670 | 1.1 / 0.4 GB | 0.38 s |
| optimized torch (4 w, pf 2) | 1,027 (×1.53) | 1.0 / 0.5 GB | 0.16 s |
| forebay default | 1,517 (×2.26) | 1.6 / 0.4 GB | 0.41 s |
| forebay tuned (`image.decode_chunk=16`) | **1,676** (×2.50 vs up / ×1.63 vs opt) | 1.6 / 0.4 GB | 0.37 s |

Non-RGB8 `Pixels` columns are kept verbatim by `prime_for` (`2f2516ec`), so priming does not transform pixels.

## Differences

- Removing the earlier `_hflip_pair` `.map` (enabled by `84b6b625`: geometric ops on non-RGB8 `Pixels` + `Normalize(scale=)`) left throughput identical (`1,516 → 1,517` default, `1,677 → 1,676` tuned) because the pipeline is TIFF-decode bound.
