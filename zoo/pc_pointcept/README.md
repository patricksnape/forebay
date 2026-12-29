# Ragged binary PLY point clouds (Pointcept pattern)

## Original loader

Models the Pointcept collation pattern for variable-length point clouds: each sample is a binary little-endian PLY file with `x, y, z, intensity` (`float32`), concatenated across the batch into flat tensors with cumulative `offsets` (`int64`). `reference.py` reads PLY files in Python workers; `reference_optimized.py` reads and collates them with vectorized NumPy and non-blocking CUDA transfers.

## Forebay pipeline

`forebay.Tensor("cloud", decoder=forebay.Decoder("pointcloud", options={"intensity": True}))` with default `Plan` (`global_batch_size=16`). Forebay decodes the binary PLY blobs natively in Rust and outputs `cloud` (`[N_total, 3]` `float32`), `cloud_intensity` (`[N_total]` `float32`), and `cloud_offsets` (`[B]` `int64`).

## Data

    python zoo/pc_pointcept/prepare.py OUT_DIR [--n 128] [--min-pts 4096] [--max-pts 16384]

Generates 128 synthetic binary little-endian PLY files with 4,096 to 16,384 points each and indexes them in place at `OUT_DIR/index` via `forebay.index.files`.

## Check

`python zoo/pc_pointcept/check.py OUT_DIR`:

| | result |
|---|---|
| `cloud` (`[N_total, 3]` `float32`) | bit-exact (`atol=0, rtol=0`) vs `reference.py` |
| `cloud_intensity` (`[N_total]` `float32`) | bit-exact (`atol=0, rtol=0`) vs `reference.py` |
| `cloud_offsets` (`[B]` `int64`) | exact match |

## Throughput

`bench.py OUT_DIR`; Ryzen 5 3600 (12 cores), RTX 2060 SUPER (8 GB), `B=16`, `ZOO_QUICK=1`, warm cache (reported in concatenated points/s because `_bench._count()` uses `len(first_tensor)`):

| | points/s | RAM / VRAM | first batch |
|---|---:|---:|---:|
| upstream default | 55.3M | 0.9 / 0.1 GB | 0.08 s |
| optimized torch | 46.6M | 0.9 / 0.1 GB | 0.16 s |
| forebay default | 187.6M | 1.3 / 0.1 GB | 0.37 s |
| forebay tuned (`io.io_threads=1, python.steps_in_flight=1`) | **235.9M** (×4.26 vs up / ×5.06 vs opt) | — | — |
| forebay primed (default / tuned) | 183.2M / 227.3M | — | — |

## Differences

- Synthetic data uses `x, y, z, intensity` only. Optional `rgb`, `normals`, and `label`/`segment` PLY properties are supported in `forebay-pointcloud` as of commit `7739d52a`.
- `optimized torch` trailed `upstream default` due to extra copies in `np.concatenate` and slicing.
