# Reuse and caching

A training run uses most rows more than once. It does so across epochs, when a plan oversamples rare
classes, when several crops come from one video, and when overlapping patches come from one volume.
Whether each use costs a new read and a new decode depends on where the earlier copy still is. forebay
keeps copies at six levels, from the plan down to the disk. Each level makes a repeated use cheaper in its
own way, and `plan_view` shows most of them before you train.

| level | what a repeated use skips | how to get it | what shows it |
|---|---|---|---|
| [the plan](#in-the-plan-oversampling) | nothing yet: it decides how often each row is used | `weights=`, `Balance`, `Mixture`, `RepeatFactor` | `plan_view`: uses per row |
| [a resident window](#a-resident-window-one-read-several-uses) | the read | `Plan(window=forebay.Window(reuse=k))` | `plan_view`: reads and bytes per step |
| [decoded pools](#decoded-pools-one-decode-several-uses) | the read and the decode | `gpu_pool_mb=` for images and video, `decoded_pool_mb=` for audio and patches | `plan_view(resolve=True)`: pool hits |
| [the page cache](#the-page-cache-warm-epochs) | the read from storage | local datasets that fit in RAM | `fincore`; `prime_for` says whether the data fits |
| [at rest](#at-rest-priming) | storing and moving the bytes twice | `forebay.prime`, `forebay.prime_for` | the prime report: unique blobs, sharing |
| [the plan's working set](#the-plans-working-set) | compiling the plan again | automatic for row-level plans | `~/.cache/forebay/working` |

## In the plan: oversampling

Reuse starts with the plan. Weights above 1, and the balance and mixture terms, give a row several uses per
epoch, so rare classes and important sources are seen more often
([Sampling and balance](sampling.md)). The plan is fixed before any read: the same seed gives the same uses
on any machine. Deciding on the extra uses costs nothing; what they cost at load time depends on the levels
below. Without a window, every use is a read of its own.

## A resident window: one read, several uses

A window plan reads blocks of adjacent rows whole into a pool of compressed bytes, and composes batches from
the rows that are resident. `reuse` is the most times one read may serve a row; the default is 4. A
repeated use of a resident row costs a pool hit instead of a read
([Shuffling and IO cost](shuffle.md#window-plans)).

The example below writes 800 small JPEGs in four classes, oversamples one class, the owls, three times, and compares what
the first 20 steps read under three plans. The plan view computes this from the plan alone, with no IO and
no GPU:

```python
--8<-- "snippets/reuse_levels.py"
```

```text
plan              uses  rows  reads  MB read
global shuffle    1000   690    610    19.11
window, reuse=1   1000   686     14    17.17
window, reuse=3   1000   655      5     6.07
```

The global shuffle reads each use separately. The scheduler merges a few neighbouring reads, which leaves 610
requests for 1,000 uses. A window with `reuse=1` reads in blocks, which cuts the requests to 14, but it still
reads each repeated use again. With `reuse=3`, the repeated uses of the owls are served from the pool: 5
requests, and a third of the bytes.

`reuse` trades randomness for reads. A row used three times while it is resident lands in nearby batches,
and the pool size sets how near: a larger `pool_mb` spreads the uses over more batches and costs host
memory ([Memory and caching](memory.md#window-plans-resident-pool)). `pipe.tradeoffs()` measures the
label diversity of each choice against an independent draw ([Explain and check](explain.md)).

## Decoded pools: one decode, several uses

A window saves the read, but each use still decodes its row. A decoded pool keeps the decoded result, so a
repeated use skips the decode as well:

- **Images** in a window plan: `forebay.tuning.Image(gpu_pool_mb=)` keeps whole decoded images in VRAM. A
  repeated use cuts a fresh crop and flip from the decoded image. With the pool on, images decode whole at
  full resolution, hit or miss, so the output never depends on whether a use hit the pool.
- **Video**: `forebay.tuning.Video(gpu_pool_mb=)` keeps a clip's shown frames in VRAM. Several units of one
  video often show the same frames: the crops of a multi-view clip, or a keyframe-aligned clip drawn again in
  an oversampled video ([Video](../guides/video.md#decoded-pools)). Random clip starts rarely repeat frames.
- **Audio and patches**: `forebay.tuning.Pools(decoded_pool_mb=)` keeps a row's decoded samples, or a
  volume's decompressed chunks, in host memory ([Audio](../guides/audio.md)).

The pools are tuning, not part of the data: they change the speed, never the batches. They are off by
default, because their memory is better spent elsewhere when nothing repeats. `plan_view` models their hits
(with `resolve=True` for images and video), so you can size one before a run.

## The page cache: warm epochs

forebay reads local files with ordinary buffered reads, so everything it reads also lands in the OS page
cache. A dataset that fits in free RAM is read from storage once; every later epoch is served from memory
([Memory and caching](memory.md#the-page-cache)). The page cache is shared by every process on the machine
and belongs to the kernel, which evicts it under pressure. Whether it holds the whole dataset is mostly a
question of the dataset's size, and that is what the next level changes.

## At rest: priming

[Priming](priming.md) writes the dataset in the layout and size the plan reads. Three things in it are reuse:

- **The training resolution.** Images stored at the size the lane crops from are often an order of
  magnitude smaller than the originals, so a dataset that did not fit in the page cache now does.
  `prime_for` reports whether it fits.
- **Values stored once.** A blob several rows use, such as a frame two optical-flow pairs share, is
  written once, at its first use. Later rows point at that copy.
- **The read order.** Rows are written in the order the plan reads them, in groups of the plan's block
  size, so a window's block read is one contiguous range.

## The plan's working set

Compiling `where`, `rows` and the weight terms gives every row its expected uses per epoch, one float64 per
row. forebay caches that result per plan and dataset version, so a later run of the same plan skips loading
every attribute ([Sampling and balance](sampling.md#the-working-set)). Any change to the dataset or its
annotations compiles it again.

## Choosing what to turn on

- **Nothing repeats** (one pass over a large dataset, no oversampling): skip the window and the pools. Prime
  for size and read order, and read in blocks.
- **The plan oversamples** over remote or large data: use a window with `reuse` around the largest
  oversampling factor, and check the label diversity in `pipe.tradeoffs()`.
- **Decode is the bottleneck and uses repeat** (`pipe.explain()` says so): add the decoded pool of the lane
  that repeats, sized from `plan_view(resolve=True)`.
- **The dataset is just larger than RAM**: prime it at the training resolution. It will often fit, and every
  epoch after the first is then served from memory.
