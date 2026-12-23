# Read tensor columns

Use the [`forebay.Tensor`][forebay.Tensor] source for stored arrays such as embeddings, latents or
per-sample coordinates. Each source row supplies the bytes of one item. The dtype and shape come from the
column's [`Kind`][forebay.kinds.Kind], recorded when the dataset was indexed or written: raw tensors,
FBZC-compressed ones, `.npy` files and a volume's chunked arrays. For a column that records none, such as a
scalar column of `forebay.index.table`, give them: `forebay.Tensor("emb", dtype=forebay.DType.FLOAT32,
shape=(512,))`.

## Fixed-size vectors

Run this example in a fresh directory with Forebay and NumPy installed. It writes two three-element
vectors, reads them in storage order and delivers a `float32` array of shape `(2, 3)` on the CPU.

```python
--8<-- "snippets/tensors.py"
```

```text
[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
```

For an existing collection of safetensors files, [ingest the columns](ingest.md#writing-a-dataset)
once and point the plan at the resulting dataset. Add a `forebay.Tensor` source for each column you need.

## Variable-length items

A column whose rows differ in length (its `Kind` shape is `(None, ...)`, as for `.npy` files of different
lengths) arrives as values plus offsets: `batch["boxes"]` holds every sample's rows end to end, and
`batch[forebay.keys.offsets_of("boxes")]` where each sample's rows start.

A pipeline reads any number of such columns, each with its own offsets. A graph dataset stores each molecule's
atom features `(n_atoms, 4)` and its bonds `(n_bonds, 2)`, a different number of each per row:

```python
--8<-- "snippets/tensors_graph.py"
```

```text
atoms (6, 4) [0, 2, 5, 6]
bonds (3, 2) [0, 1, 3, 3]
```

Sample `i`'s atoms are `batch["atoms"][offsets[i]:offsets[i + 1]]`, and likewise for its bonds; the third molecule
has no bonds, so its two offsets are equal. Each such column is decoded by an engine of its own, and the engines
join with the pipeline's other sources (`Image`, padded `Tensor`, `Bytes`, `Fields`) on the same rows. A sample
that fails to read in any column is replaced, whole, in every column.

To get a padded array instead, give `pad=`. Suppose each sample has up to 32 boxes and each box contains four
float32 coordinates: `forebay.Tensor("boxes", pad=32)` delivers `batch["boxes"]` of shape `(B, 32, 4)`. For item
`i`, the first `batch["boxes_len"][i]` rows contain boxes and the remaining rows are zero. Use the reported
lengths to exclude padding from the loss. A sample with more rows than `pad` stops the run with an error that names
its row count, so pad to at least the longest sample.

Short arrays such as boxes can also live in the table itself, as lists: a row of
`forebay.index.table("data/ds", {"image": paths, "boxes": boxes}, ...)` holds a list of `[x1, y1, x2, y2]` lists or an
`(n, 4)` array. `forebay.Fields("boxes")` delivers them end to end with their offsets, as stored.
`forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=32)` delivers `(B, 32, 4)` as float32 and
[moves them with the image](augment.md#targets-through-the-sizing-transforms).

## Store tensors compressed

`forebay.writer.Tensor(dtype, shape, codec=forebay.Codec.FBZC)` stores each array as a chunked, lossless zstd
blob. Arrays of more than one byte per element are byte-shuffled first, which helps zstd on floats and
integers. `forebay.Tensor` reads the column as it reads a raw one: the dataset records the codec, dtype and shape,
and the batch holds the same values.

```python
--8<-- "snippets/tensors_compressed.py"
```

```text
(4, 64, 64) 0.0
```

Compression helps when the data is compressible, such as masks, sparse features or smooth fields, and when the
dataset sits on remote storage, where fewer bytes mean less transfer time. Random floating-point data barely
compresses, so keep such columns raw. The plan's read sizes are the compressed sizes. For a ragged tensor the
decoded size sets the row count, which must be a whole number of rows and at most `shape[0]`; an item that does not
fit, or a blob that does not decode, counts as a failed read, on either decoder.

Where an item decompresses follows `forebay.Tensor(decompress=)`, the option `forebay.Image` also takes:

- `forebay.Decompress.AUTO` (the default) decompresses on the GPU of a CUDA pipeline when nvCOMP is installed
  (`pip install nvidia-libnvcomp-cu13`, or `-cu12`), else on the CPU.
- `forebay.Decompress.GPU` requires nvCOMP and a CUDA pipeline. The source uploads the compressed bytes, nvCOMP
  decompresses a batch's chunks in one call, and a kernel undoes the byte shuffle in place in the batch. PCIe
  carries the compressed bytes.
- `forebay.Decompress.CPU` decodes each item on the decode threads (`forebay.tuning.Loader(threads=)`, swept by
  `forebay.tune`): straight into the batch on a CPU pipeline, and before the upload on a GPU pipeline.

With a window plan the items of a window's batch decode concurrently on either decoder.

The GPU decoder checks every frame's structure (zstd magic, stated size, block chain) and the decoded size before it
launches; an item that fails the check is decoded on the CPU, which counts it as a failed read when it is corrupt.
It cannot see damage inside a compressed block, which nvCOMP may not survive: for data that is not trusted, use
`forebay.Decompress.CPU`.

Smooth float32 `(256, 256)` arrays, 20,000 items, batches of 256 to a GPU (Ryzen 5 3600, RTX 2060 SUPER, 32 GB): raw
41,000 samples/s, stored 39x smaller (127 MB against 4.9 GB), decoded on the CPU 18,000 samples/s, decoded on the GPU 80,000 samples/s. For `(64, 64)`
arrays the three are 89,000, 85,000 and 105,000 samples/s.

Tensors attached to video are read raw; a `forebay.Tensor` beside a `forebay.Video` refuses a compressed
column.

## Tensors attached to video

When each video has a caption embedding, a `forebay.Tensor` source beside the `forebay.Video` delivers the
embedding with every clip from that video. For a time series, such as speech features at 50 rows per second,
set `rate=50` to read just the clip's window. The [video guide](video.md#features-with-the-clip)
shows both kinds of column in one batch. For 3D scans, [boxes of volumes](augment.md#boxes-of-volumes-3d)
(`Plan(units=forebay.Boxes(...))`) read spatial crops from a chunked volume.
