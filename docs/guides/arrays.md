# Chunked arrays

Climate reanalyses, satellite stacks and imaging volumes are often one large array stored in chunks, such as a Zarr
store. A model trains on windows of it: 24 hours of a 64 x 64 patch of the globe, say. `forebay.index.zarr` indexes
the array in place, the plan's [`forebay.Grid`][forebay.Grid] makes each window a sample, and a
[`forebay.Tensor`][forebay.Tensor] source of the array reads the windows. Each step reads a
chunk once however many of its windows overlap it, and a pool of decoded chunks serves later steps.

```python
--8<-- "snippets/zarr_windows.py"
```

```text
112 windows; (8, 12, 16, 16)
```

## Windows

`Plan(units=forebay.Grid(array, size=(...), stride=(...)))` says what a sample is: a size along each axis, in the
order of the array's shape, and the stride between origins. `None` takes an axis whole. The default stride is the
window's size, so windows tile the array without overlap; a smaller stride makes them overlap. Windows lie wholly
inside the array: along an axis of `n` cells, the origins are `0, stride, 2 * stride, ...` while
`origin + size <= n`. The windows run in C order over the origins, and each has its origin along each axis in a
column `origin_<axis>`, named after the array's dimension names (`forebay.Fields("origin_time", "origin_lat",
"origin_lon")` delivers them; `origin_0`, `origin_1`, ... when the array names none). The plan shuffles, shards
across ranks, filters (`where="origin_time >= 24"`), weights and resumes windows as it does rows, and
`plan.view()` and `plan.samples()` count them before any chunk is read. Another window size is another plan.

`forebay.index.zarr(dataset, store, array)` writes the index into `dataset`: one row, the array, a column of kind
`Kind(Codec.ZARR, dtype, shape)`. Beside the manifest it records the array's shape, dimension names, chunk grid, data
type, fill value, codecs and each chunk's stored size. It copies nothing.

## What the index reads

The store is a local Zarr v3 array with a regular chunk grid. Its codecs are `bytes` (either byte order), then
`zstd`, or `blosc` with the LZ4, LZ4HC or Zstandard compressor and byte shuffle or none. Indexing refuses other arrays
with the reason: sharded arrays, `transpose`, `gzip`, `crc32c`, Blosc's BloscLZ, zlib and Snappy compressors, and bit
shuffle. The data types are booleans, signed and unsigned integers of 8 to 64 bits, and floats of 16, 32 and 64 bits.

## How windows are read

For each step, `forebay.Tensor` maps the step's windows to the chunks they overlap, and reads each of those chunks
once with one ranged read, however many windows share it. The decode threads (`forebay.tuning.Python(threads=)`)
decode the chunks and cut every window from them. A chunk the store does not hold is the array's fill value.

With `forebay.Tuning(pools=forebay.tuning.Pools(decoded_pool_mb=))`, decoded chunks stay in a host pool for later
steps. A chunk in the pool is neither read nor decoded again. When the pool is full it drops the chunk the plan
needs furthest ahead, and keeps no chunk needed later than every chunk it holds. The pool never changes the windows:
a chunk from the pool is the chunk a read decodes.

A chunk that cannot be read or decoded fails every window that overlaps it. Each such window is replaced, whole, by
another window of its batch, and `batch["failures"]` counts it. With
`to_torch(failed_step=forebay.FailedStep.DELIVER)`, a step whose every window failed is delivered with its windows
zeroed, and `batch["valid"]` is False for each of them.

`pipe.explain()` reports, per window, the chunks the windows overlap, the chunks read, the pool's hits, and the
stored bytes read per byte of window delivered.

## Performance

`bench/zarr/windows.py` compares forebay's window reads with xarray and dask on the same windows in the same order: a
synthetic store of one float32 variable, 2920 x 181 x 360 in chunks of 24 x 91 x 90, and windows of 24 x 64 x 64 at
strides of 12 x 32 x 32, in batches of 32, delivered on the host from a warm page cache. xarray opens the store with
dask arrays on its chunks, and each batch's windows are computed together with `dask.compute` on the threaded
scheduler, so the batch's shared chunks are read once. On a Ryzen 5 3600 (12 threads, 32 GB):

| Loader | Codec | Decoded pool | Windows/s | Chunks read per window | Stored bytes read per window byte |
|---|---|---|---:|---:|---:|
| xarray + dask | Zstandard | | 179 | | |
| forebay | Zstandard | off | 1,403 | 3.40 | 5.37 |
| forebay | Zstandard | 128 MB | 2,267 | 1.73 | 2.73 |
| forebay | Zstandard | 512 MB | 6,246 | 0.31 | 0.50 |
| forebay | Zstandard | 2 GB (the whole array, 761 MB decoded) | 10,699 | 0.002 | 0.002 |
| xarray + dask | Blosc (LZ4, shuffle) | | 180 | | |
| forebay | Blosc (LZ4, shuffle) | off | 1,397 | 3.39 | 4.08 |
| forebay | Blosc (LZ4, shuffle) | 2 GB | 11,884 | 0.001 | 0.002 |

Each window overlaps 3.6 chunks. In a shuffled plan the windows of one batch rarely share a chunk, so reading each
chunk once per step saves about 6% of the reads; the pool, which reuses chunks across steps, saves the rest. With no
pool every window reads more than five times its own bytes, because a chunk of 24 x 91 x 90 holds more than a window
of 24 x 64 x 64 takes from it.
