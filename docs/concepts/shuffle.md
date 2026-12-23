# Shuffling and IO cost

Imagine drawing 32 images from a single tar archive. If they sit next to
one another, a single read can fetch all 32. If they’re scattered throughout
the archive, you can either make many small reads or read the gaps too.

Shuffling changes which images you read together. That affects both the
time you spend waiting for data and the examples your model sees in a batch.
The best choice depends on what’s stored next to what.

| Order | How Forebay forms batches | When to try it |
|---|---|---|
| [`Shuffle.GLOBAL`][forebay.options.Shuffle.GLOBAL] (default) | Shuffle all samples afresh each epoch. | Start here and use it as a baseline. |
| [`Runs(k)`][forebay.Runs] | Keep `k` consecutive samples together. | Nearby samples are already well mixed. |
| [`Blocks(b, w)`][forebay.Blocks] | Read blocks of `b` neighbours and mix samples within a window of `w` blocks. | You want larger reads and more mixing than runs provide. |
| [`Shuffle.NONE`][forebay.options.Shuffle.NONE] | Read in storage order every epoch. | Evaluation or a sequential pass. |
| [`StorageWindow`][forebay.StorageWindow] | Choose samples from blocks held in memory. | You repeat samples or apply rules to each batch. |

All these orders are reproducible with the same plan and seed.

## Measure it

This example packs the [256 tutorial images](../getting-started/first-pipeline.md)
into one file in random order. Once you’ve written the file,
[`plan.view`](../guides/plan-view.md) can estimate the reads for eight steps
of 32 images without loading the pixels or using a GPU.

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

A global shuffle needs 162 reads for 256 images because Forebay combines nearby ranges. Those reads transfer
2.07 MB for 1.54 MB of images. The extra bytes come from the gaps.

`Runs(8)` puts four groups of eight neighbours in each batch. It takes 30 reads
to fetch the same images, with no extra bytes in this example. This only works
when several images share a file. If each JPEG is a separate object, consider
[priming](priming.md) first.

By default, Forebay merges ranges separated by up to 16 KiB locally and
256 KiB on remote stores. For this small file the remote setting reduces the
global shuffle to nine requests but transfers 11.4 MB. You can adjust the
threshold with `forebay.tuning.IO(coalesce_kb=...)`.

## Is it random enough?

Now try the original folder of JPEGs. The paths are sorted by class, so
eight neighbours are likely to share a label. How many of the four classes
appear in each batch?

```python
--8<-- "snippets/shuffle_mix.py"
```

```text
forebay.Shuffle.GLOBAL classes per batch: [4, 4, 4, 4, 4, 4, 4, 4]
forebay.Runs(8)    classes per batch: [3, 3, 3, 2, 3, 3, 3, 3]
forebay.Blocks(4, 16) classes per batch: [4, 4, 3, 3, 4, 4, 4, 4]
```

With `Runs(8)`, one batch contains only two classes. With `Blocks(4, 16)`,
seven of the eight batches contain all four. Blocks let you mix samples
from different parts of the dataset while still reading neighbours together.

[`pipe.tradeoffs()`][forebay.Pipeline.tradeoffs] compares reads, bytes,
estimated throughput and batch diversity for several plans.
[Can you trust the order?](../guides/plan-quality.md) shows how to check
for patterns that a count of distinct labels might miss.

## Window plans

Suppose you oversample a rare class. You may need the same image three times
in an epoch. A window plan can read the image once and keep it in memory
until the pipeline has used it three times.

Forebay reads blocks of neighbouring rows into a pool of compressed data in
host memory. The plan chooses batches from this pool. The defaults are 16 MB
per block (`block_mb`), 256 MB per pool (`pool_mb`) and up to four uses of
each row per read (`reuse`). [Batch rules](sampling.md#what-a-batch-may-hold-rules)
such as `Distinct` and `PerBatch` use a window to choose samples together.

Reusing a row while it’s in memory brings its appearances closer together.
Increasing `pool_mb` spreads them over more batches and uses more memory.
[Memory and caching](memory.md#window-plans-resident-pool) explains why you
should budget for about four pools.

A window saves reads. A [decoded pool](reuse.md#a-resident-window-one-read-several-uses)
can also save the work of decoding the image again.
