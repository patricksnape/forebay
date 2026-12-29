# Chunked arrays

Suppose you have a temperature reading for every hour at each point on a
grid. To train a model on the previous 12 hours in a small region, you
need a slice along all three axes. Each slice is one **window** and
becomes one sample in the batch.

A **chunk** is the piece of the array that the store reads at a time.
You can change the size of your windows without rewriting the chunks.
Forebay works out which chunks each batch needs.

## Windows

### Create a small Zarr array

This example runs on the CPU. You’ll need Forebay, NumPy, Zarr 3, xarray
and Dask. Run it in a fresh directory, since it creates a store at
`data/climate.zarr`.

Start with 48 time steps on a 40 × 40 grid. Each chunk holds eight time
steps for a 16 × 16 region. [`forebay.index.zarr`][forebay.index.zarr]
records the array in `data/climate-index` and leaves the data in place.

```python
--8<-- "snippets/zarr_windows.py:store"
```

### Count the windows

Choose the window size and stride in the same order as the array's axes.
The stride is the distance from the start of one window to the next.

```python
--8<-- "snippets/zarr_windows.py:grid"
```

```text
112 windows
```

Where does 112 come from? A window must fit entirely inside the array.
The first time window covers steps 0 through 11. The next starts at 6
and shares six steps with the first. The last starts at 36.

| Axis | Length | Window size | Stride | Possible starts |
|---|---:|---:|---:|---|
| Time | 48 | 12 | 6 | 0, 6, 12, 18, 24, 30, 36 |
| Latitude | 40 | 16 | 8 | 0, 8, 16, 24 |
| Longitude | 40 | 16 | 8 | 0, 8, 16, 24 |

There are 7 × 4 × 4 combinations. `plan.samples(0)` can count them
before Forebay reads a single chunk.

Omit `stride` for non-overlapping windows. Use `None` in the size to take
a whole axis. To try a different size or stride, build new
[`Patches`][forebay.Patches] over the same index.

### Read a batch and check its coordinates

Ask for the starting coordinates of each window alongside the temperature
values. The column names come from the dimension names in the store.
For unnamed axes, use `origin_0`, `origin_1` and so on.

```python
--8<-- "snippets/zarr_windows.py:pipe"
```

Use those coordinates to select the same region with xarray and compare
the values for every window in the first epoch.

```python
--8<-- "snippets/zarr_windows.py:check"
```

```text
(8, 12, 16, 16)
```

Each batch holds eight windows. The remaining axes are time, latitude
and longitude. Because the coordinates travel with the samples, the
comparison also works when the plan shuffles the windows.

You can filter on the coordinates with `where="origin_time >= 24"`.
[`plan.view()`](plan-view.md) shows which windows the plan selects.
You can weight, distribute and resume them in the same way as rows.

## What the index reads

`forebay.index.zarr` indexes one local Zarr v3 or Zarr v2 (`.zarray`,
`order="C"`) array with a regular chunk grid. The index stores one row
for the array. It records the shape, dimension names, chunk grid, data
type, fill value, codecs and stored size of each chunk.

| Feature | Supported values |
|---|---|
| Data type | Boolean, signed or unsigned integers of 8 to 64 bits, and 16-, 32- or 64-bit floats |
| Byte order | Either little-endian or big-endian |
| Compression after the `bytes` codec | Zstandard, or Blosc with LZ4, LZ4HC or Zstandard |
| Blosc shuffle | Byte shuffle or none |

Indexing reports unsupported layouts and codecs, including sharded
arrays, `transpose`, `gzip`, `crc32c`, BloscLZ, zlib, Snappy and bit shuffle.

## How windows are read

The first window needs time steps 0 through 11. One chunk covers steps
0 through 7 and another covers steps 8 through 15. A neighbouring window
may need both. When two windows share a chunk in the same step, Forebay
reads it once. The threads set by `forebay.tuning.Python(threads=...)`
decode chunks and assemble the windows.

The example reserves 1 MiB of host memory for decoded chunks. A later
batch can reuse any chunk still in this pool. When space runs out, Forebay
keeps the chunks it will need soonest. To see whether the pool is helping,
check [`pipe.explain()`](../concepts/explain.md). It reports pool hits,
chunks read and bytes read relative to the size of the windows.

A chunk absent from the store takes the array's fill value. If a stored
chunk fails to read or decode, every window that needs it fails.
By default, Forebay replaces each failed window with a readable one
from the batch. If the whole batch fails, Forebay uses the nearest readable
batch. `batch["failures"]` counts the failures. With
`on_failure=forebay.OnFailure.ZERO` the failed windows contain zeros and
their entries in `batch["valid"]` are false.
See [how Forebay handles failed reads](../concepts/model.md#samples-that-cannot-be-read).

## Performance

In this benchmark a window overlaps 3.6 chunks on average. Shuffling
means that windows in the same batch rarely share a chunk. Reusing
chunks across batches makes a larger difference. For Zstandard, a
512 MB pool reduced the average reads per window from 3.40 to 0.31.

<details markdown="1">
<summary>Compare Forebay and xarray with Dask</summary>

`bench/zarr/windows.py` reads the same windows in the same order on a
Ryzen 5 3600 with 12 threads, 32 GB of RAM and a warm page cache.
The `float32` array has shape `(2920, 181, 360)` and chunks of
`(24, 91, 90)`. Each batch contains 32 windows of `(24, 64, 64)` at
strides of `(12, 32, 32)`. Dask computes a whole batch together with
the threaded scheduler so the windows can share reads.

| Loader | Codec | Decoded pool | Windows/s | Chunks read per window | Stored bytes read per window byte |
|---|---|---|---:|---:|---:|
| xarray + Dask | Zstandard | | 179 | | |
| Forebay | Zstandard | off | 1,403 | 3.40 | 5.37 |
| Forebay | Zstandard | 128 MB | 2,267 | 1.73 | 2.73 |
| Forebay | Zstandard | 512 MB | 6,246 | 0.31 | 0.50 |
| Forebay | Zstandard | 2 GB (the whole array, 761 MB decoded) | 10,699 | 0.002 | 0.002 |
| xarray + Dask | Blosc (LZ4, shuffle) | | 180 | | |
| Forebay | Blosc (LZ4, shuffle) | off | 1,397 | 3.39 | 4.08 |
| Forebay | Blosc (LZ4, shuffle) | 2 GB | 11,884 | 0.001 | 0.002 |

</details>
