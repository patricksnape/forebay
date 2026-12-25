# Read tensor columns

Use [`forebay.Tensor`][forebay.Tensor] when each dataset row contains an
array, such as an embedding or a list of bounding boxes. The first question
is whether the arrays all have the same shape.

| What each row contains | What you get in a batch |
|---|---|
| A vector of three numbers | One array of shape `(batch, 3)` |
| A list of varying length | All the values together, with offsets marking each list |
| A list of at most three items, with `pad=3` | Three slots per sample, with the length of each list |

If the samples are windows of **one large array**, see [Chunked arrays](arrays.md).

## Fixed-size vectors

Run this example in an empty directory with NumPy and Forebay installed.
It writes two vectors as raw bytes and reads them back in storage order.

```python
--8<-- "snippets/tensors.py"
```

```text
[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
```

`shape=(3,)` describes a single vector. Forebay adds the batch dimension,
so `batch["embedding"]` has shape `(2, 3)`. The raw bytes carry no type
information, which is why the source specifies `dtype` too.

When the column's [`Kind`][forebay.kinds.Kind] records both the type and
the shape, `forebay.Tensor("embedding")` is enough. For an existing collection
of safetensors files, [ingest the columns](ingest.md#writing-a-dataset)
once and add one source for each column you need.

## Variable-length items

Suppose each row describes a molecule. Each atom has four features and
each bond connects two atoms. The three molecules below have two, three
and one atoms respectively. The last molecule has no bonds.

### Find an item with offsets

Use `None` for the dimension that varies. Here `(None, 4)` allows any
number of atoms, with four features per atom.

```python
--8<-- "snippets/tensors_graph.py:packed"
```

```text
atoms (6, 4) [0, 2, 5, 6]
bonds (3, 2) [0, 1, 3, 3]
```

All six atoms share one array. Two consecutive offsets give the start
and stop of a sample's slice, as in NumPy. For example, the second
molecule has atoms `batch["atoms"][2:5]` and bonds `batch["bonds"][1:3]`.
The third molecule's bond slice is `[3:3]`, which is empty.

Each column has its own offsets. For sample `i`, use
`offsets = batch[forebay.keys.offsets_of("atoms")]` and take
`batch["atoms"][offsets[i]:offsets[i + 1]]`.

### Pad to a fixed length

If your model expects a rectangular array, read the same molecules with
room for three atoms each.

```python
--8<-- "snippets/tensors_graph.py:padded"
```

```text
(3, 3, 4) [2, 3, 1]
```

The axes are molecule, atom and feature. For the last molecule only
the first atom is real. Forebay fills the other two slots with zeros.
Use `batch["atoms_len"]` to exclude the padding from your loss. Choose
`pad` large enough for the longest item. A longer item raises an error.

For short lists such as boxes you can also store the coordinates in the
table passed to `forebay.index.table`. Read them with `forebay.Fields("boxes")`
for values and offsets. To [transform boxes with an image](augment.md#targets-through-the-sizing-transforms),
use `forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=32)`.
With four coordinates per box, the result has shape `(batch, 32, 4)`.

When you read several columns together and one fails, the default
[replacement policy](../concepts/model.md#samples-that-cannot-be-read)
replaces the whole sample. This keeps the columns aligned.

## Store tensors compressed

Masks and smooth fields often compress well. When reading from a remote
store, a smaller file can save more time than it takes to decompress.
For random floating-point data, try storing the values uncompressed first.

Use `codec=forebay.Codec.FBZC` when you write the column. The reader
gets the codec, shape and type from the dataset.

```python
--8<-- "snippets/tensors_compressed.py"
```

```text
(4, 64, 64) 0.0
```

The batch contains all four masks, and their sum is still zero. FBZC
compresses chunks with Zstandard. For elements wider than one byte, it
first groups bytes from the same position in each element. Both steps
are lossless.

Use `decompress=` on the source to choose where decompression runs.

| [`forebay.On`][forebay.On] | What happens |
|---|---|
| `AUTO` (default) | A CUDA pipeline uses nvCOMP when available. Otherwise the CPU decompresses the data. |
| `CPU` | The decode threads unpack the data before any transfer to the GPU. |
| `GPU` | The compressed bytes travel to the GPU. This requires a CUDA pipeline and [nvCOMP](../getting-started/install.md#gpu-requirements). |

**Use `decompress=forebay.On.CPU` for untrusted data.** Forebay checks the
structure and size of compressed frames before sending them to nvCOMP.
It can still miss damage inside a block, which may cause GPU decompression
to fail. Frames that fail the initial checks go to the CPU decoder.

<details markdown="1">
<summary>Compare read speeds for smooth arrays</summary>

This run read 20,000 smooth `float32` arrays in batches of 256 on a
Ryzen 5 3600 with 32 GB of RAM and an RTX 2060 SUPER. For the larger
arrays, compression reduced storage from 4.9 GB to 127 MB.

| Array shape | Uncompressed (samples/s) | CPU decompression (samples/s) | GPU decompression (samples/s) |
|---|---:|---:|---:|
| `(64, 64)` | 89,000 | 85,000 | 105,000 |
| `(256, 256)` | 41,000 | 18,000 | 80,000 |

</details>

## Tensors attached to video

Add a `Tensor` source alongside `forebay.Video` to return the same
embedding with every clip from a video. For a time series, give the
feature rate instead. With `rate=50`, Forebay reads the matching part
of a sequence with 50 feature vectors per second. The
[video guide](video.md#features-with-the-clip) shows both in one batch.
Use uncompressed columns for tensors attached to video.

For spatial crops of a 3D scan, see [Patches of volumes](augment.md#patches-of-volumes-3d).
