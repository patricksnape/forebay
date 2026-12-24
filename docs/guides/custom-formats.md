# Custom formats

Suppose your data is in a format that Forebay does not read, such as point clouds in PLY
files. You can teach Forebay the format by writing a *decoder*: Rust code that turns the
bytes of one row into that row's part of a batch.

The decoder is all you write. A [`forebay.Tensor`][forebay.Tensor] source names it, and
Forebay does the rest as for a built-in format. It plans the steps, reads the bytes, runs
the decoder on its threads and replaces samples that fail. Resuming and previewing work
too.

This page first uses a decoder from Python, then shows how the point-cloud decoder in
`crates/forebay-pointcloud` is made. If you would rather stay in Python, see [Bring your
own loader](custom-loaders.md).

!!! warning "Unstable until Forebay 0.1"
    `forebay.Decoder` and the `decoder` module of `forebay-source` may change in any release before 0.1.
    Decoders are linked into Forebay's own build and registered by name. Plugins that are built separately
    are not supported. A decoder is the only way to add a format: sources and engines are Forebay's own.

## Use a decoder from Python

Name the decoder with [`forebay.Decoder`][forebay.Decoder], in a `forebay.Tensor` source
of the column that holds the bytes.

```python
--8<-- "snippets/extension_pointcloud.py"
```

```text
[('points', 'float32', True, (3,))]
(18, 3) [0, 0, 4, 12, 18] [1, 7, 3, 5]
```

The first line of output is what `decoder.outputs()` returns: the name, dtype, raggedness
and shape of each output. This decoder has one, `points`, with three `float32` values per
point.

### Read a ragged output

Point clouds have different numbers of points, so the output is *ragged*. The batch holds
the rows of every sample end to end, here 18 points for four clouds. Two more entries tell
you where each sample is.

| Entry | What it holds |
|---|---|
| `batch[forebay.keys.offsets_of("cloud")]` | `B + 1` offsets, starting at 0. Sample `i` is `batch["cloud"][offsets[i]:offsets[i + 1]]`. |
| `batch[forebay.keys.length_of("cloud")]` | The number of rows of each sample. |

Look at the offsets above. The first two are equal, so the first cloud has no points.

`pipe.item_at(position)` cuts out the rows of one sample in the same way.

### Name the outputs

The first output has the name of the source. That is the column, `batch["cloud"]`, or the
name you pass with `forebay.Tensor(..., name=)`. The others are named after it. The
intensities of a cloud are in `batch[forebay.keys.field_of("cloud", "intensity")]`, which
is `cloud_intensity`.

One decoder can therefore read several columns. You can also read one column twice, under
two names and with different options, for example to get two streams from one file.

`name=` is the only other argument that `forebay.Tensor(..., decoder=)` takes. The decoder
decides the rest.

### Choose a decoder

`forebay.Decoder.available()` lists the decoders in your build. Pass options as a dict, as
in `forebay.Decoder("pointcloud", {"intensity": True})`.

| Name | Decodes | Outputs | Options |
|---|---|---|---|
| `pointcloud` | Binary little-endian PLY files | `points`, delivered under the source's name: ragged `float32`, `(N, 3)` per sample | `intensity`: if `True`, adds `<name>_intensity`, `float32` `(N,)` |
| `npy` | Raw little-endian rows, as the column's kind `Kind(forebay.Codec.RAW, dtype, (None, *row))` describes them. These are `.npy` files indexed by `forebay.index.files` or `forebay.index.table`, or a `forebay.writer.Tensor(dtype, (None, ...))` column. | The column's name: the rows, ragged. Null where a row has no bytes. | None. The kind gives the dtype and row shape. |
| `image_tiles` | The images that `forebay.ingest.tokenize(column=forebay.ingest.Chat(images=...))` writes ([Conversations with images](language-models.md#conversations-with-images)) | The column's name: ragged `uint8`, `(frames, 3, tile, tile)` per sample | `tile`: the size of a tile, 512 by default |

You rarely need to name the last two. `forebay.Tensor` uses `npy` when it reads a column
of `.npy` rows, and `forebay.Image(select=forebay.Tiles())` uses `image_tiles`.

A misspelt name or option raises an error when you build the pipeline. The error lists the
ones that exist.

### Combine it with other sources

You can read a decoded column alone, with `forebay.Fields(...)`, or beside `Image`,
`Tensor`, `Bytes` and other decoded columns. All of them deliver the same rows. If a
sample fails in one, Forebay replaces the whole sample in all of them.

## What a decoder provides

A decoder implements one trait, from the `decoder` module of the `forebay-source` crate.
Your crate depends on `forebay-source` alone and never on the engine.

```rust
--8<-- "crates/forebay-source/src/decoder.rs:trait"
```

The trait has three methods.

**`outputs`** declares the entries of the batch. They are fixed when the decoder is
opened. Each `Output` has a dtype and a shape per sample. The shape is fixed
(`Output::fixed`) or ragged (`Output::ragged`, a variable number of rows of one shape).
`.nullable()` says that a sample can be null.

**`measure`** reports how many rows an item adds to each ragged output. Read only what you
need to count, such as a header. The engine allocates what you report, so bound the count
by the number of bytes in the item.

**`decode`** writes the item into its slots. `out.get::<f32>(k)` is the slice of output
`k` for this item. It is zeroed and exactly as long as the item's rows. Asking for the
wrong dtype is an error and never reinterprets the bytes.

### Memory and threads

The engine allocates each output once per batch and gives every item its own slice. A
decoder writes in place and allocates nothing per item. For a GPU pipeline, the outputs
are in pinned host memory, and the engine uploads from there without another copy.
[`forebay.tuning.Python(pinned_mb=)`][forebay.tuning.Python] sets the size of that memory.

The engine calls `measure` and `decode` from several threads at once, so keep no state
between items.

### What an item holds

An item has its bytes, its row in the dataset and its draw key. Under `Spans(seconds=)` it
also has `item.span`, the span of the row that the sample covers.

The draw key is the only source of randomness a decoder may use. The sample is then the
same for any number of threads, any layout of ranks and after a resume.

## The point-cloud decoder

A *registration* gives the decoder its name and says how to open it.

```rust
--8<-- "crates/forebay-pointcloud/src/lib.rs:registration"
```

`open` receives a spec. It holds the column, the options and `spec.kind`, which is the
codec, dtype and shape that the dataset's manifest records for the column, or `None`.

Read the options with `spec.bool`, `spec.int`, `spec.float`, `spec.str` and `spec.ints`.
`spec.float` also accepts a whole number. `spec.only` refuses options you do not know. An
option should change what the decoder delivers. A setting that changes only the speed
belongs in `forebay.Tuning`.

`open` returns the decoder's own type. The engine is compiled for that type and calls
`measure` and `decode` directly.

The decoder itself counts the points of a cloud from the header in `measure`. In `decode`,
it converts each vertex straight into the batch.

```rust
--8<-- "crates/forebay-pointcloud/src/lib.rs:decoder"
```

### Allow for new types and values

Later releases may add fields and values to the types of the interface. Two habits keep
your decoder compiling. Build the types with their constructors: `Registration::new`,
`Item::new`, `Output::ragged` and `Spec::new`. In a `match` on `Codec`, `DType`, `Value`
or `DecodeError`, add an arm for values you do not know.

## Failures and nulls

What should a decoder do with a truncated file or the wrong format? Return
`DecodeError::Corrupt`, from either `measure` or `decode`. Forebay then replaces the whole
sample with another from its batch, as it does for every source. All outputs of the slot,
its fields, `row`, `position` and draw key come from the substitute. `batch["failures"]`
counts it.

If every sample of a step fails, Forebay uses the batch of a nearby step, or raises an
error if there is none. You can choose another policy. See [Samples that cannot be
read](../concepts/model.md#samples-that-cannot-be-read).

Return `DecodeError::Fatal` for a bug in the decoder. It stops the pipeline.

A missing value is not a failure. If the output is nullable, mark the sample with
`out.set_null(k)`. The batch then has `batch[forebay.keys.is_null_of(name)]`, which is
`True` for each null sample. The values of such a sample are zero, and it has no ragged
rows. The `npy` decoder does this for a row without bytes.

## Test a decoder without the engine

`forebay_source::decoder::decode_batch` decodes a batch from bytes that your test makes.
It needs no dataset, files or threads.

```rust
--8<-- "crates/forebay-pointcloud/src/lib.rs:test"
```

Run it with `cargo test -p forebay-pointcloud`. It needs neither CUDA nor FFmpeg.

## Register it in the build

Add your decoder in three places.

1. List its crate in the workspace `Cargo.toml`, under `members` and
   `[workspace.dependencies]`.
2. Add a dependency on the crate to `python/Cargo.toml`.
3. Add its registration to the list in `python/src/decode.rs`.

```rust
--8<-- "python/src/decode.rs:registry"
```

Rebuild with `pip install -e ./python`, and `forebay.Decoder.available()` lists it. The
built-in `npy` decoder, in `crates/forebay-tensor`, uses the same trait and is registered
in the same way.

## What the extension point does not cover

- **GPU decoding.** A decoder reads one blob column and runs on the CPU. GPU decoders wait
  for the [GPU contract](../development/gpu-contract.md).
- **Parts of a value.** A decoder gets the whole value of a row and cannot ask for ranges
  of it. A value must be smaller than 4 GiB.
- **Clips.** Under `Clips`, a decoder sees its row and not the clip. Under
  `Spans(seconds=)`, `item.span` holds the start and length in seconds, the same span that
  the audio beside it covers. A decoder of a format indexed by time can cut that span
  itself.
- **Planning by cost.** The plan cannot budget a batch by a decoder's points or rows.
- **Augmentation.** A decoder delivers data. Transform it in a `.map`.
