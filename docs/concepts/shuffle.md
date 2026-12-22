# Shuffling and IO cost

The more random a plan's order, the more reads it costs. On a local NVMe drive that barely matters. On
an object store, where every GET has a fixed latency and a price, reads are often the whole budget.
forebay makes the trade explicit: the plan's shuffle setting picks an order, and the
[plan view](../guides/plan-view.md) shows what that order will read before you run anything.

| order | what a batch is | reads | use for |
|---|---|---|---|
| [`forebay.Shuffle.GLOBAL`][forebay.options.Shuffle.GLOBAL] (default) | any items from anywhere, in a fresh permutation each epoch | one per item | local data, and as the reference behaviour |
| [`forebay.Runs(k)`][forebay.Runs] | `batch / k` runs of `k` storage-adjacent items | one per run | object stores, when `k` neighbours per batch is acceptable |
| [`forebay.Blocks(b, w)`][forebay.Blocks] | items of blocks of `b` adjacent items, mixed within windows of `w` blocks | one per block | object stores; more mixing than runs at the same read size |
| [`forebay.Shuffle.NONE`][forebay.options.Shuffle.NONE] | storage order every epoch | sequential | evaluation |
| [`Plan(window=forebay.StorageWindow(...))`][forebay.StorageWindow] | composed from a resident pool of whole blocks, each read reused up to `reuse` times | one per block | oversampling, balance and batch rules over remote data |

Every order is deterministic. The same seed gives the same steps on any machine and on any number of
GPUs, and `state_dict()` resumes exactly.

[Can you trust the order?](../guides/plan-quality.md) measures how close a plan comes to a true shuffle.

## Measure it

The plan view replays the planner without IO and without a GPU. Here the toy images are packed into one
file, as they would be in a shard on S3, and each order plans the same 8 steps of 32 images:

```python
--8<-- "snippets/shuffle_io.py"
```

```text
plan                  reads  MB read
forebay.Shuffle.GLOBAL    162     2.07
forebay.Runs(8)          30     1.54
forebay.Blocks(16, 4)     14     1.54
forebay.Shuffle.NONE      8     1.54
forebay.StorageWindow(reuse=2)      1     1.54
```

The global order touches 256 scattered images. The read scheduler merges ranges of one file at most 16 KiB
apart, into 162 reads, and a merged read also fetches the bytes between the wanted images, so they read 2.1 MB
for 1.5 MB of images. A remote store merges across 256 KiB (`forebay.tuning.IO(coalesce_kb=)` sets it), where
the same order is 9 GETs that read 11.4 MB. Runs and blocks read only what they use. On a real dataset the gap
grows with its size: a global shuffle
over a 1 TB dataset in 100 MB shards has almost no neighbours to coalesce.

## Is it random enough?

Fewer reads means the items of a batch are less independent. With `forebay.Runs(8)`, each batch holds
`batch / 8` groups of storage neighbours. If the storage order is random, as `build_pack` and
[`forebay.priming.prime_for`][forebay.priming.prime_for] write it, neighbours are unrelated items and this costs nothing.

If the storage order means something, such as one class per shard or the frames of one video, use blocks
with a wide window or a window plan, and check the label mix per batch in the plan view. The toy dataset
was indexed from sorted class folders, so it is stored by class. Runs drop to 2 or 3 of its 4 classes per
batch; wide-window blocks keep most of them:

```python
--8<-- "snippets/shuffle_mix.py"
```

```text
forebay.Shuffle.GLOBAL classes per batch: [4, 4, 4, 4, 4, 4, 4, 4]
forebay.Runs(8)    classes per batch: [3, 3, 3, 2, 3, 3, 3, 3]
forebay.Blocks(4, 16) classes per batch: [4, 4, 3, 3, 4, 4, 4, 4]
```

[`Pipeline.tradeoffs()`][forebay.Pipeline.tradeoffs] runs this comparison for you. It plans a set of
candidate orders and reports their reads, bytes, estimated throughput and batch diversity side by side
([Explain and check](explain.md#tradeoffs)).

## Window plans

A window plan lets a row be used several times for one read. Use it when the plan oversamples or
applies batch rules over remote data.

It reads whole blocks of adjacent rows, each about `block_mb` MB (default 16), into a host pool of
`pool_mb` MB (default 256) of compressed bytes. It then composes batches from the resident rows, and each read can
serve a row up to `reuse` times (default 4). Oversampling, through weights above 1 or
[balance terms](sampling.md), then costs pool hits instead of new reads. Batch rules such as `Distinct`
and `PerBatch` need a window plan, because they choose each batch from the pool
([rules](sampling.md#what-a-batch-may-hold-rules)).

`reuse` trades randomness for reads. A row used three times while resident lands in nearby batches, and the
pool size sets how near: a larger `pool_mb` spreads the uses over more batches. `pipe.tradeoffs()` measures
the label diversity of each choice against an independent draw ([Explain and check](explain.md#tradeoffs)).

What a window saves, with numbers, is in [Reuse and caching](reuse.md#a-resident-window-one-read-several-uses);
a GPU decoded pool on top of it skips the decode as well. The window's host memory is about four pools
([Memory and caching](memory.md#window-plans-resident-pool)).
