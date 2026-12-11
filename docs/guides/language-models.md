# Language models

Language-model pretraining reads tokenized corpora: long arrays of token ids, cut into fixed-length windows.
[`Pipeline.tokens`][forebay.Pipeline.tokens] delivers those windows as `int32` batches on the GPU. The corpus
stays in the files a tokenizer wrote (Megatron `.bin`/`.idx`, NumPy `.npy`, datatrove `.ds` or raw arrays), read
in place from a local disk or an object store. The plan sets the order, blends corpora by weight and resumes
exactly, as it does for images.

```python
--8<-- "snippets/tokens_pretrain.py"
```

```text
(32, 1024) (32, 1024) torch.int32 cuda
code share: 0.300
steps per epoch: 55
```

## Indexing a corpus

[`forebay.index.tokens`][forebay.index.tokens] lists the files, reads only their headers
and sizes, and writes the dataset's manifest. The files, in path order, are one stream of tokens: the end of
one file runs on into the next. A file larger than `piece_mb` (1 GiB by default) becomes several rows, so a row
of the manifest is a piece of a file.

| Files | Format | Token dtype |
|---|---|---|
| `.bin` with its `.idx` (Megatron-LM, NeMo, NeMo Curator) | `TokenFormat.MEGATRON` | from the `.idx` |
| `.npy` arrays | `TokenFormat.NUMPY` | from the header |
| `.ds` with `.ds.index` (datatrove, nanotron) | `TokenFormat.DATATROVE` | `dtype=` |
| headerless arrays (OLMo and Dolma, nanoGPT's `.bin`) | `TokenFormat.RAW` | `dtype=` |

The format follows the extension unless `format=` names it. Token ids are `uint16`, `uint32` or `int32`, and
every batch holds them as `int32`.

`path=forebay.index.Template(...)` reads fields from each file's path, such as the corpus in the example. They
become row attributes, which `forebay.Mixture` and `forebay.attributes` read.

## Windows

Each source is one stream of tokens. Window `j` of a source holds its tokens `[j * seq_len, j * seq_len +
seq_len + 1)`, so consecutive windows share one token: the last target of a window is the first input of the
next. A batch's `tokens` is `(B, seq_len + 1)`. The inputs are `tokens[:, :-1]` and the next-token targets
`tokens[:, 1:]`, both views of one tensor.

Windows are cut from the stream as it is, so a window can span the end of one document and the start of the
next, as in GPT-2, Megatron and OLMo pretraining.

With every batch come, per sample, `position`, `epoch`, `row` (the row that holds the window's first token),
`source` (the source's code), `window` (the window's number in its source: its first token is `window *
seq_len`) and `source_epoch` (the window's pass over its source).

## Order and reads

The plan's `shuffle` sets the order of every source's windows, afresh each epoch.

| `Plan(shuffle=)` | Order | Reads |
|---|---|---|
| `forebay.Shuffle.GLOBAL` (the default) | every window of the source, permuted | one read per window |
| `forebay.Blocks(block, window)` | `block` consecutive windows per read; the windows of `window` blocks permuted together | one read per block |
| `forebay.Shuffle.NONE` | the source front to back | about 1 MiB per read |

`Blocks` makes the reads large. Disks and object stores deliver far more bytes in reads of 1 MiB and more than
in the few KB of one window. A block of about 1 MiB of tokens is a good default: `block = 2**20 // ((seq_len +
1) * bytes_per_token)`, 128 for 2048-token windows of `uint32` ids. The windows of a step come from at most
`window` blocks, which the lane reads once and keeps until the stream has passed them, so memory is
`window` blocks per source. `pipe.explain()` recommends a block when small reads hold training back.

The order is a function of the seed and the position. Any position's window is computed on its own, so
`pipe.item_at`, `pipe.batch_at`, `pipe.plan_view` and resuming from a checkpoint read no other window.

## Blending corpora

`Plan(weights=forebay.Mixture(attr, proportion={...}))` blends the sources that an attribute names. Each block
of 4096 samples (positions 0 to 4095, 4096 to 8191, and so on) holds each source's share exactly, and within a
block the sources are spread as evenly as whole samples allow. Sources not named in `proportion` share what is left, by their token counts. Each source
cycles through its own epochs, so a small source that is weighted up repeats, each pass in a fresh order, while
a large one is still in its first.

An epoch of the pipeline (`pipe.epoch(e)`, `pipe.steps_per_epoch(e)`) is as many samples as all the sources'
windows together. `batch["epoch"]` counts these epochs, and `batch["source_epoch"]` counts each source's own
passes.

## What the plan takes

A token plan takes `seed`, `global_batch_size`, `world_size`, `rank`, `shuffle` and `weights`. It raises for
`units`, `window`, `rule`, `where`, `order`, `epoch_size`, a `last` other than `Last.WRAP`, `draws`,
`shuffle=forebay.Runs(...)`, and weights other than a `Mixture` with `proportion`.
