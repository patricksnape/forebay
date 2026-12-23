# Custom formats

A custom format is a decoder: Rust code that turns one row's bytes into that row's part of a batch. You do not write
a source: a [`forebay.Tensor`][forebay.Tensor] source of the column names the decoder, and Forebay does the rest: it
plans the steps, reads the bytes, runs the decoder on its threads, replaces a sample that fails to decode, and
resumes and previews the batches as for every built-in format. This page builds the point-cloud decoder in
`crates/forebay-pointcloud` as the worked example.

!!! warning "Unstable until Forebay 0.1"
    The extension point (the `decoder` module of `forebay-source`) and `forebay.Decoder` may change in any release
    before 0.1. Decoders are linked into Forebay's own build and registered by name; separately built plugins are not
    supported. A decoder is the only way to add a format: sources and engines are Forebay's own.

Its types can grow without breaking a decoder: build them with their constructors (`Registration::new`,
`Item::new`, `Output::ragged`, `Spec::new`), and give a `match` on `Codec`, `DType`, `Value` or `DecodeError` an arm
for values a later release adds.

## Use a decoder from Python

[`forebay.Decoder`][forebay.Decoder] names a decoder of the build and its options. A `forebay.Tensor` source of the
blob column reads the column with it, `forebay.Tensor("cloud", decoder=forebay.Decoder("pointcloud"))`:

```python
--8<-- "snippets/extension_pointcloud.py"
```

```text
[('points', 'float32', True, (3,))]
(18, 3) [0, 0, 4, 12, 18] [1, 7, 3, 5]
```

`decoder.outputs()` names the decoder's outputs. The first arrives under the source's name, by default its
column (`batch["cloud"]`, or the key given with `forebay.Tensor(..., name=)`); the others are named after it,
such as the point cloud's intensities, `batch[forebay.keys.field_of("cloud", "intensity")]` (`cloud_intensity`).
Each source's outputs take its own name, so one decoder can read several columns, and one column can be read twice
under two names with other options, such as two streams of one file. `forebay.Tensor(..., decoder=)` takes no other
option than `name=`: the decoder decides its outputs. A ragged output holds every sample's rows end to end. Beside it,
`batch[forebay.keys.offsets_of("cloud")]` has `B + 1` offsets from 0, so sample `i` is
`batch["cloud"][offsets[i]:offsets[i + 1]]`, and `batch[forebay.keys.length_of("cloud")]` has each sample's row
count. A sample with no points has two equal offsets: the first sample above. `pipe.item_at(position)` cuts one sample's rows and offsets the same way.

`forebay.Decoder.available()` lists the decoders of the build. The build has three. Two are what built-in sources
use for formats a column's `Kind` names: `forebay.Tensor` reads a column of `.npy` rows with `npy`, and
`forebay.Image(select=forebay.Tiles())` reads tiled images with `image_tiles`.

| Name | Decodes | Outputs | Options |
|---|---|---|---|
| `pointcloud` | binary little-endian PLY files | `points` (delivered under the source's name): float32 `(N, 3)` per sample, ragged | `intensity=True` adds `<name>_intensity` (`forebay.keys.field_of`): float32 `(N,)` |
| `npy` | raw little-endian rows, as the column's kind `Kind(forebay.Codec.RAW, dtype, (None, *row))` gives them: `.npy` files indexed by `forebay.index.files` or `forebay.index.table`, or a `forebay.writer.Tensor(dtype, (None, ...))` column | the column's name: the rows, ragged; null where a row has no bytes | none: the kind gives the dtype and row shape |
| `image_tiles` | the images `forebay.ingest.tokenize(column=forebay.ingest.Chat(images=...))` writes ([Conversations with images](language-models.md#conversations-with-images)) | the column's name: uint8 `(frames, 3, tile, tile)` per sample, ragged | `tile=` (default 512) |

A decoded column is read alone, with `forebay.Fields(...)`, or beside `Image`, `Tensor`, `Bytes` and other decoded
columns of the same rows: a sample that fails in any of them is replaced, whole, in all of them. An unknown name or option fails when the pipeline is
built, and the error lists the names or options there are.

## What a decoder provides

A decoder implements one trait from the `decoder` module of the `forebay-source` crate, Forebay's neutral source
interface. Its extension crate depends on `forebay-source` alone, never on the engine:

```rust
--8<-- "crates/forebay-source/src/decoder.rs:trait"
```

- `outputs` declares the batch keys, fixed when the decoder is opened. Each `Output` has a dtype, a shape per sample
  that is fixed (`Output::fixed`) or ragged (`Output::ragged`: a variable number of rows of one shape), and whether a
  sample can be null (`.nullable()`).
- `measure` reports how many rows each ragged output gets from an item. It reads only what counting needs, such as a
  header, and bounds the count by the item's bytes, since the engine allocates what it reports.
- `decode` writes the item into its slots. `out.get::<f32>(k)` is output `k`'s slice for this item, zeroed and
  exactly as long as the item's rows. A slot of the wrong dtype is an error, never a reinterpretation.

The engine allocates each output once per batch and hands each item its own slice, so a decoder writes in place and
allocates nothing per item. On a GPU pipeline the outputs are pinned host memory, which the engine uploads from with
no further copy ([`forebay.tuning.Python(pinned_mb=)`][forebay.tuning.Python] sizes it). The engine calls both
methods from several threads at once, so a decoder keeps no state between items.

An item is its bytes, its dataset row, its draw key and, under `Spans(seconds=)`, the span of its row the sample
covers (`item.span`). The draw key is the only source of randomness a decoder may use: a sample is then the same on
any thread count, rank layout or resume.

## The point-cloud decoder

A registration names the decoder and opens it from a spec: the column, the options and the column's kind
(`spec.kind`: codec, dtype and shape, as the dataset's manifest records them, or `None`). An option changes what the
decoder delivers; anything that only changes speed belongs in `forebay.Tuning`. `spec.only` refuses unknown options, and
`spec.bool`, `spec.int`, `spec.float`, `spec.str` and `spec.ints` read the others (`spec.float` takes a whole number
too).
`open` returns the decoder's own type, so the engine that runs it is compiled for that type and calls `measure` and
`decode` directly:

```rust
--8<-- "crates/forebay-pointcloud/src/lib.rs:registration"
```

The decoder counts a cloud's points from its header in `measure`, and converts each vertex straight into the batch's
slots in `decode`:

```rust
--8<-- "crates/forebay-pointcloud/src/lib.rs:decoder"
```

## Failures and nulls

`decode` and `measure` return `DecodeError::Corrupt` for an item that cannot decode: a truncated file, a wrong format.
The engine replaces that sample, whole, with another sample of its batch, under the same policy as every source: each
output of the slot, its fields, `row`, `position` and draw key come from the substitute, and `batch["failures"]`
counts it. A step whose every sample fails raises. `DecodeError::Fatal` stops the pipeline: use it for a decoder bug.

A nullable output's decoder marks a sample with `out.set_null(k)`. The batch then carries
`batch[forebay.keys.is_null_of(name)]`, True at each null sample, whose values are zero and whose ragged rows are
none. The `npy` decoder marks a row with no bytes null.

## Test a decoder without the engine

`forebay_source::decoder::decode_batch` runs the batch step on bytes a test makes, with no dataset, files or threads:

```rust
--8<-- "crates/forebay-pointcloud/src/lib.rs:test"
```

`cargo test -p forebay-pointcloud` runs it with no CUDA or FFmpeg.

## Register it in the build

A decoder joins the build in three places:

1. its crate in the workspace `Cargo.toml` (`members` and `[workspace.dependencies]`);
2. a dependency on it in `python/Cargo.toml`;
3. its registration in the list in `python/src/decode.rs`:

```rust
--8<-- "python/src/decode.rs:registry"
```

After a rebuild (`pip install -e ./python`), `forebay.Decoder.available()` lists it. The built-in `npy` decoder
(`crates/forebay-tensor`) is registered the same way, through the same trait.

## What the extension point does not cover

- One blob column per decoder, decoded on the CPU. GPU decoders wait for the [GPU contract](../development/gpu-contract.md).
- The whole value of a row: a decoder cannot ask for ranges of it. A value is under 4 GiB.
- The clips of `Clips`: a decoder sees its row, not the clip. Under `Spans(seconds=)` it is told the span:
  `item.span` holds its start and length in seconds, the span the audio beside it covers, and a decoder of a
  time-indexed format cuts it.
- Planning by a decoder's costs (budgets over points or rows).
- Augmentation: decoders deliver data, and `.map` stages transform it.
