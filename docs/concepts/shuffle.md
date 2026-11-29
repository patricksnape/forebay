# Shuffling and IO cost

How random the order of a plan is decides how many reads it costs. On a local NVMe drive that barely
matters; on an object store, where every GET has a fixed latency and a price, it is often the whole
budget. forebay makes the trade explicit: `Plan(shuffle=)` picks an order, and the
[plan view](../guides/plan-view.md) tells you what it will read before you run anything.

| order | what a batch is | reads | use for |
|---|---|---|---|
| [`forebay.Shuffle.GLOBAL`][forebay.options.Shuffle.GLOBAL] (default) | any items from anywhere, a fresh permutation each epoch | one per item | local data; the reference behaviour |
| [`forebay.Runs(k)`][forebay.Runs] | `batch / k` runs of `k` storage-adjacent items | one per run | object stores, when `k` neighbours per batch is acceptable |
| [`forebay.Blocks(b, w)`][forebay.Blocks] | items of blocks of `b` adjacent items, mixed within windows of `w` blocks | one per block | object stores; more mixing than runs at the same read size |
| [`forebay.Shuffle.NONE`][forebay.options.Shuffle.NONE] | storage order every epoch | sequential | evaluation |
| [`Plan(window=forebay.Window(...))`][forebay.Window] | composed from a resident pool of whole blocks, each read reused up to `reuse` times | one per block | oversampling, balance and batch rules over remote data |

## Measure it

The plan view replays the planner without IO or a GPU. Here the toy images are packed into one file
(as they would be in a shard on S3) and each order plans the same 8 steps of 32 images:

```python
--8<-- "snippets/shuffle_io.py"
```

```text
plan                  reads  MB read
forebay.Shuffle.GLOBAL        54     6.21
forebay.Runs(8)               26     1.73
forebay.Blocks(16, 4)         14     1.54
forebay.Shuffle.NONE           8     1.54
forebay.Window(reuse=2)        1     1.54
```

The global order touches 256 scattered images. The read scheduler coalesces nearby ranges into 54 GETs,
but those GETs fetch the bytes between the wanted images too: 6.2 MB for 1.5 MB of images. Runs and blocks
read what they use. On a real dataset the gap widens with its size: a global shuffle over a 1 TB dataset
in 100 MB shards has essentially no neighbours to coalesce.

## Is it random enough?

Locality trades away independence between the items of a batch: with `forebay.Runs(8)` each batch holds
`batch / 8` groups of storage neighbours. If storage order is random (as `build_pack` and
[`forebay.bake_for`][forebay.bake_for] write it), neighbours are unrelated items and this costs nothing. If
storage order is meaningful (one class per shard, frames of one video), pick blocks with a wide window, or
a window plan, and check the label mix per batch in the plan view. The toy dataset was indexed from
sorted class folders, so its storage order is by class:

```python
--8<-- "snippets/shuffle_mix.py"
```

```text
forebay.Shuffle.GLOBAL  classes per batch: [4, 4, 4, 4, 4, 4, 4, 4]
forebay.Runs(8)         classes per batch: [3, 3, 3, 2, 3, 3, 3, 3]
forebay.Blocks(4, 16)   classes per batch: [4, 4, 3, 3, 4, 4, 4, 4]
```

[`Pipeline.tradeoffs()`][forebay.Pipeline.tradeoffs] does this for you: it plans a set of candidate
orders and reports reads, bytes, estimated throughput and batch diversity side by side
([Explain and check](explain.md)).

## Window plans

A window plan reads blocks of about `block_mb` of adjacent rows whole into a host pool of `pool_mb` and
composes batches from what is resident. Each read can serve a row up to `reuse` times, so
oversampling (weights above 1, [balance terms](sampling.md)) costs pool hits instead of new reads, and
batch rules (`Distinct`, `PerBatch`) can be satisfied from the pool. With a GPU decoded pool (`forebay.tuning.Image(gpu_pool_mb=)`) the decoded
images stay on the GPU too, and repeated uses get a fresh crop and flip without decoding again.

All of these orders are deterministic: the same seed gives the same steps on any machine and any
number of GPUs, and `state_dict()` resumes exactly.
