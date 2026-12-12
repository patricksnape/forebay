# Read tensor columns

Use [`Pipeline.tensor`][forebay.Pipeline.tensor] for stored arrays such as embeddings, latents or
per-sample coordinates. Each source row supplies the bytes of one item. Specify the dtype and shape
used to write those bytes so Forebay can lay them out in the batch.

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
once and point the plan at the resulting dataset. Add a `tensor` call for each column you need.

## Variable-length items

Suppose each sample has up to 32 boxes and each box contains four float32 coordinates. Use
`tensor("boxes", forebay.DType.FLOAT32, (32, 4), ragged=True)`. The array in `batch["boxes"]` has
shape `(B, 32, 4)`. For item `i`, the first `batch["boxes_len"][i]` rows contain boxes and the
remaining rows are zero. Use the reported lengths to exclude padding from the loss.

## Store tensors compressed

`forebay.writer.Tensor(dtype, shape, codec=forebay.Codec.FBZC)` stores each array as a chunked, lossless zstd
blob. Arrays of more than one byte per element are byte-shuffled first, which helps zstd on floats and
integers. `Pipeline.tensor` reads the column as before: the dataset records the codec, so the call takes the
same dtype and shape and the batch holds the same values.

```python
--8<-- "snippets/tensors_compressed.py"
```

```text
(4, 64, 64) 0.0
```

Compression helps when the data is compressible, such as masks, sparse features or smooth fields, and when the
dataset sits on remote storage, where fewer bytes mean less transfer time. It costs CPU time: the lane decodes
each item on its own CPU threads, straight into the batch on the CPU and before the upload on the GPU. Random
floating-point data barely compresses, so keep such columns raw. The plan's read sizes are the compressed sizes.
For a ragged tensor the decoded size sets the row count, which must be a whole number of rows and at most
`shape[0]`; an item that does not fit, or a blob that does not decode, counts as a failed read.

Tensors attached to video are read raw; `Pipeline.tensor` after `video` refuses a compressed column.

## Tensors attached to video

When each video has a caption embedding, append `tensor` after `video` to deliver the embedding
with every clip from that video. For a time series, such as speech features at 50 rows per second,
set `rate=50` to read just the clip's window. The [video guide](video.md#features-with-the-clip)
shows both kinds of column in one batch. For 3D scans, [volume patch sampling](ingest.md#volumes)
reads spatial crops from a chunked volume.
